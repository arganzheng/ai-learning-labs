#!/usr/bin/env bash
# 没有 RDMA 网卡，用 Soft-RoCE（内核模块 rdma_rxe，在普通网卡上模拟 RDMA）逐条验证：
# 容器里跑 RDMA 要设备文件、要能锁内存、要有 GID；RDMA 设备归哪个 netns。
# 只验证「通不通」，带宽没有参考意义；没有 GPU，不涉及 GPUDirect RDMA。
# 依赖：Linux（内核带 rdma_rxe）、docker、sudo、iproute2（rdma 命令）。
set -uo pipefail
cd "$(dirname "$0")"
IMG=rdma-lab:1; DEV=/dev/infiniband/uverbs0
say() { printf '\n### %s\n' "$*"; }
run() { printf '$ %s\n' "$*"; "$@" 2>&1; }
d() { docker run --rm "$@" 2>&1; }
cleanup() { docker rm -f srv >/dev/null 2>&1; sudo ip netns del srv 2>/dev/null; sudo rdma system set netns shared >/dev/null 2>&1; sudo rdma link del rxe0 >/dev/null 2>&1; }
trap cleanup EXIT

docker build -q -t $IMG . >/dev/null || exit 1
sudo modprobe -r mlx5_ib mana_ib 2>/dev/null   # 有的 Azure 机器自带 mlx5_0，先卸掉，只留 rxe0（它才是 uverbs0）
sudo modprobe rdma_rxe || exit 1
NIC=$(ip -o route get 1.1.1.1 | sed -E 's/.* dev ([^ ]+).*/\1/')
sudo rdma link add rxe0 type rxe netdev "$NIC" || exit 1

say "0 宿主机上的 RDMA 设备"
run uname -r; run rdma link; [ "$(cat /sys/class/infiniband_verbs/uverbs0/ibdev)" = rxe0 ] || { echo "uverbs0 不是 rxe0"; exit 1; }; run rdma system; run ls /dev/infiniband
say "0 GID 表：每个 IP 生成一条，RoCE v2"
for i in 0 1 2 3; do p=/sys/class/infiniband/rxe0/ports/1
  g=$(cat $p/gids/$i 2>/dev/null); [ -n "$g" ] && [ "$g" != 0000:0000:0000:0000:0000:0000:0000:0000 ] &&
  echo "GID[$i]  $g  $(cat $p/gid_attrs/types/$i 2>/dev/null)  $(cat $p/gid_attrs/ndevs/$i 2>/dev/null)"; done
V4=$(for i in 0 1 2 3; do grep -q '^0000:0000:0000:0000:0000:ffff:' /sys/class/infiniband/rxe0/ports/1/gids/$i && echo $i && break; done)
echo "IPv4 对应的 GID 下标：$V4"

say "1 不给设备文件：sysfs 里看得到设备，打不开"
d $IMG sh -c 'ls /sys/class/infiniband; ls /dev/infiniband; ibv_devinfo'
say "2 给设备文件"
d --device $DEV $IMG sh -c 'ls /dev/infiniband; ibv_devinfo | head -20'

# 一对容器跑 ib_write_bw：$1 是说明，其余是给两边的 docker 参数
pair() { say "$1"; shift; docker rm -f srv >/dev/null 2>&1; echo "docker 参数：--device $DEV $*"
  docker run -d --name srv "$@" --device $DEV $IMG ib_write_bw -d rxe0 -x "$V4" -s 65536 -n 200 -F >/dev/null; sleep 2
  local ip; ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' srv); [ -n "$ip" ] && [ "$ip" != "invalid IP" ] || ip=127.0.0.1
  d "$@" --device $DEV $IMG sh -c "echo \"ulimit -l   \$(ulimit -l)\"; echo \"CapEff      \$(awk '/CapEff/{print \$2}' /proc/self/status)  \$(capsh --decode=\$(awk '/CapEff/{print \$2}' /proc/self/status) | grep -o cap_ipc_lock || echo 没有 cap_ipc_lock)\"
    timeout 60 ib_write_bw -d rxe0 -x $V4 -s 65536 -n 200 -F $ip >/tmp/o 2>&1; r=\$?; grep -iE 'MR|resources|GID index|GID:|#bytes|^ 65536' /tmp/o | grep -v 'QPs'; echo \"退出码 \$r\""
  docker rm -f srv >/dev/null 2>&1; }

pair "3 能锁的内存只有 64 KB，也没有 IPC_LOCK" --network host --ulimit memlock=65536:65536
pair "4 加上 IPC_LOCK，memlock 仍是 64 KB" --network host --ulimit memlock=65536:65536 --cap-add IPC_LOCK
pair "5 没有 IPC_LOCK，memlock 不限" --network host --ulimit memlock=-1:-1
pair "6 容器用自己的 netns，GID 还是宿主机网卡的" --ulimit memlock=-1:-1
say "6 容器自己的 netns 里，GID 表读到什么"
d --device $DEV $IMG sh -c "ip -br addr; cat /sys/class/infiniband/rxe0/ports/1/gids/$V4; cat /sys/class/infiniband/rxe0/ports/1/gid_attrs/ndevs/$V4"

say "7 netns 改成 exclusive：已经有别的网络命名空间时改不了"
run sudo rdma system set netns exclusive
say "7 重新加载内核模块，加载时就设成 exclusive"
sudo rdma link del rxe0; docker rm -f srv >/dev/null 2>&1
sudo modprobe -r rdma_rxe; for m in mlx5_ib mana_ib rdma_ucm rdma_cm iw_cm ib_cm ib_uverbs ib_umad ib_core; do sudo modprobe -r $m 2>/dev/null; done
run sudo modprobe ib_core netns_mode=0; sudo modprobe rdma_rxe; sudo rdma link add rxe0 type rxe netdev "$NIC"
run rdma system
echo "[宿主机]"; run rdma link
echo "[容器]"; d --device $DEV $IMG sh -c 'echo "sysfs: $(ls /sys/class/infiniband)"; ibv_devinfo | head -4'
say "7 把设备移进一个容器的 netns"
docker run -d --name srv --device $DEV $IMG sleep 300 >/dev/null
sudo ip netns attach srv "$(docker inspect -f '{{.State.Pid}}' srv)"   # rdma 命令只认名字
run sudo rdma dev set rxe0 netns srv
echo "[宿主机]"; run rdma link
echo "[这个容器]"; docker exec srv sh -c 'rdma link; ibv_devinfo | head -4' 2>&1
echo "[另一个容器]"; d --device $DEV $IMG sh -c 'ibv_devinfo | head -4'
exit 0
