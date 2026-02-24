import os, json, time, statistics, requests

API_URL = os.getenv("API_URL", "http://localhost:8000")
QFILE = os.path.join(os.path.dirname(__file__), "questions.jsonl")

def main():
    with open(QFILE, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    lat = []
    citation_ok = 0

    for r in rows:
        payload = {"question": r["question"], "mode": "hybrid", "top_k": 6}
        t0 = time.time()
        resp = requests.post(f"{API_URL}/query", json=payload, timeout=120)
        dt = time.time() - t0
        lat.append(dt)

        if resp.status_code >= 400:
            print("ERROR:", resp.text)
            continue
        data = resp.json()
        if data.get("sources"):
            citation_ok += 1

    print("Requests:", len(rows))
    print("Citation coverage:", f"{citation_ok}/{len(rows)}")
    if lat:
        print("Latency p50:", f"{statistics.median(lat):.2f}s")
        print("Latency p90:", f"{statistics.quantiles(lat, n=10)[8]:.2f}s")
        print("Latency max:", f"{max(lat):.2f}s")

if __name__ == "__main__":
    main()
