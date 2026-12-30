cd "$(dirname "$0")"; . ../common.sh
b=$PWD/../build/db; rm -rf $b; cp -R ../../mini-c10/17-tests $b; cd $b
clangd --version | head -1
echo "=== 1. 没有编译数据库"
echo "\$ clangd --check=minic10/ops/add.cpp"; clangd --check=minic10/ops/add.cpp 2>&1 | grep -vE "IncludeCleaner|cc1. args" | cut -c1-300 || true
echo "=== 2. 配置一次之后"
cmake -S . -B build -G Ninja > /dev/null
python3 -c 'import json; d=json.load(open("build/compile_commands.json")); print(len(d), "entries"); print(json.dumps([e for e in d if e["file"].endswith("ops/add.cpp")], indent=2))'
ln -sf build/compile_commands.json .
echo "\$ clangd --check=minic10/ops/add.cpp"; clangd --check=minic10/ops/add.cpp 2>&1 | grep -vE "IncludeCleaner|cc1. args" | cut -c1-300 || true
