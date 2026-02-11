import requests
import time
import statistics
import argparse
import json

def benchmark(api_url, image_urls, requests_count, budget):
    successes = 0
    latencies = []
    
    print(f"Starting benchmark on {api_url}/scan")
    print(f"Samples: {len(image_urls)} | Repeats: {requests_count} | Budget: {budget}ms")
    print("-" * 50)
    
    total_reqs = 0
    
    for _ in range(requests_count):
        for img_url in image_urls:
            total_reqs += 1
            payload = {
                "image_url": img_url,
                "time_budget_ms": budget
            }
            
            try:
                # Measure e2e client side time
                t0 = time.time()
                resp = requests.post(f"{api_url}/scan", json=payload)
                t1 = time.time()
                
                client_latency = (t1 - t0) * 1000
                
                if resp.status_code == 200:
                    data = resp.json()
                    # We can use server reported latency or client side
                    # Client side includes network overhead
                    latencies.append(client_latency)
                    
                    if data.get("ok") and data.get("results"):
                        successes += 1
                else:
                    print(f"Error {resp.status_code}: {resp.text}")
                    
            except Exception as e:
                print(f"Request failed: {e}")

    if not latencies:
        print("No successful requests.")
        return

    avg_lat = statistics.mean(latencies)
    p95_lat = statistics.quantiles(latencies, n=20)[18]  # 19th bucket is 95%
    
    print(f"\nResults:")
    print(f"Total Requests: {total_reqs}")
    print(f"Success Rate:   {successes/total_reqs*100:.1f}%")
    print(f"Avg Latency:    {avg_lat:.2f} ms")
    print(f"P95 Latency:    {p95_lat:.2f} ms")

if __name__ == "__main__":
    # Example usage: python scripts/benchmark.py --url http://localhost:8000
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--images", nargs="+", default=[
        "https://upload.wikimedia.org/wikipedia/commons/8/84/EAN13.svg", # Clean vector
        # Add real world difficult examples here
    ])
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--budget", type=int, default=30)
    
    args = parser.parse_args()
    
    benchmark(args.url, args.images, args.count, args.budget)
