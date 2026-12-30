"""torch.no_grad() 影响谁：别的线程、同一个线程上的别的协程。需要 torch==2.14.0"""
import asyncio
import threading

import torch


def show(name):
    print(f"{name}: {torch.is_grad_enabled()}")


with torch.no_grad():
    show("1. main thread, in the with block")
    t = threading.Thread(target=show, args=("2. another thread             ",))
    t.start()
    t.join()
show("3. main thread, after the block ")


async def eval_step():
    with torch.no_grad():
        await asyncio.sleep(0)            # 在 with 块里把线程让出去


async def train_step():
    show("4. another coroutine            ")


async def main():
    await asyncio.gather(eval_step(), train_step())


asyncio.run(main())
