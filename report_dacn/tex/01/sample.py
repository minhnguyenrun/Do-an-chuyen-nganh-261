import multiprocessing as mp
import time

def worker(num):
    """thread worker function"""
    print(f'Worker: {num} started')
    time.sleep(1)
    return num * num

if __name__ == '__main__':
    with mp.Pool(processes=4) as pool:
        results = pool.map(worker, range(10))
    print(f"Results: {results}")
