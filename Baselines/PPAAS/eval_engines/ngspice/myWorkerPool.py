import multiprocessing as mp
import os
import traceback

def worker_loop(task_queue, result_queue, worker_cls, worker_args, worker_kwargs):
    worker = worker_cls(*worker_args, **worker_kwargs)
    try:
        while True:
            if os.getppid() == 1:
                print("parent dead", flush=True)
                break
            task = task_queue.get()
            if task is None:
                break

            tid, args = task
            try:
                result = worker(*args)
            except Exception as exc:
                # Always answer a submitted task. Otherwise the parent blocks
                # forever in result_queue.get() after a worker-side exception.
                print("worker task failed:", repr(exc), flush=True)
                traceback.print_exc()
                result = "fail"
            result_queue.put((tid, result))
    finally:
        try:
            worker.close()
        except Exception as exc:
            print("worker close failed:", repr(exc), flush=True)

class WorkerPool:

    def __init__(self, worker_cls, n_workers, *worker_args, **worker_kwargs):
        self.task_queue = mp.Queue()
        self.result_queue = mp.Queue()
        self.task_id = 0

        self.workers = []

        for _ in range(n_workers):
            p = mp.Process(
                target=worker_loop,
                args=(
                    self.task_queue,
                    self.result_queue,
                    worker_cls,
                    worker_args,
                    worker_kwargs
                )
            )
            p.start()
            self.workers.append(p)

    def submit(self, *args):
        tid = self.task_id
        self.task_queue.put((tid, args))
        self.task_id += 1
        return tid

    def get(self):
        return self.result_queue.get()

    def close(self):
        for _ in self.workers:
            self.task_queue.put(None)

        for p in self.workers:
            p.join()
