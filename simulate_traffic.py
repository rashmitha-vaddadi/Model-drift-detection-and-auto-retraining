import requests
import time

BASE_URL = "http://a952669674ed646dcb28a61ccd8ec04a-581486518.us-east-1.elb.amazonaws.com"

# ── Phase 1: Normal traffic (movie reviews — model's comfort zone) ──
normal_texts = [
    "This movie was absolutely wonderful and heartwarming",
    "Terrible film with bad acting and a weak plot",
    "The director did an amazing job with the cinematography",
    "I fell asleep halfway through this boring movie",
    "A masterpiece of modern cinema that moved me to tears",
    "The screenplay was brilliant and the cast was perfect",
    "Worst movie I have seen this year complete waste of time",
    "An outstanding performance by the lead actress",
    "The plot was predictable and the dialogue felt forced",
    "A visually stunning film with a powerful message",
    "Disappointing sequel that ruined the original story",
    "The humor was clever and the pacing was excellent",
    "Dull and lifeless acting throughout the entire film",
    "One of the best thrillers I have watched in years",
    "The ending was rushed and made no sense at all",
    "Beautiful storytelling with incredible emotional depth",
    "Awful special effects and a nonsensical storyline",
    "A gripping tale that kept me on the edge of my seat",
    "Overrated film that fails to deliver on its promises",
    "The soundtrack was phenomenal and perfectly matched every scene",
    "Painfully slow with no real character development",
    "An instant classic that deserves every award",
    "The worst dialogue I have ever heard in a movie",
    "Genuinely funny and heartfelt from start to finish",
    "A complete mess of a film with no clear direction",
]

# ── Phase 2: Drifted traffic (out-of-domain — model has never seen this) ──
drifted_texts = [
    "The kubernetes pod autoscaler failed to handle the traffic spike causing 503 errors",
    "Bearish divergence on RSI with MACD crossover suggests shorting the equity position",
    "The senator filibustered the congressional budget resolution stalling bipartisan talks",
    "Deploy the microservices architecture using docker compose with nginx reverse proxy",
    "The central bank raised interest rates by 50 basis points to combat inflation",
    "Migrate the legacy monolith to serverless lambda functions on AWS infrastructure",
    "The parliamentary committee voted to impeach following the corruption scandal",
    "Implement CI CD pipeline with github actions terraform and ansible playbooks",
    "Quantitative easing policy expanded the federal reserve balance sheet significantly",
    "The webpack bundle size optimization reduced initial load time by 40 percent",
    "Supreme court ruling on gerrymandering affects midterm electoral district boundaries",
    "Refactor the GraphQL resolver to batch database queries using dataloader pattern",
    "Bond yields inverted signaling potential recession in the next fiscal quarter",
    "The sprint retrospective highlighted technical debt in the authentication microservice",
    "Bipartisan infrastructure bill allocates funding for semiconductor manufacturing subsidies",
    "Scale the elasticsearch cluster horizontally to handle increased ingestion throughput",
    "The derivatives market showed increased volatility after the margin call cascade",
    "Configure prometheus alertmanager to send pagerduty notifications on SLA breaches",
    "Coalition government collapsed after vote of no confidence in the prime minister",
    "The database sharding strategy reduced p99 latency from 200ms to 45ms",
    "Fiscal deficit widened as tax revenue declined amid the economic downturn",
    "Optimize the react render cycle using memo and usecallback to prevent rerenders",
    "The trade embargo imposed sanctions on semiconductor exports to restricted nations",
    "Load balancer health checks failing due to DNS resolution timeout in the VPC",
    "Monetary policy tightening led to capital flight from emerging market economies",
    "This is neither good or bad",
    "This is bad or good"
]


def send_requests(texts, phase_name):
    """Send a list of texts to /predict and track results"""
    print(f"\n{'='*60}")
    print(f"  {phase_name}")
    print(f"{'='*60}")

    for i, text in enumerate(texts):
        response = requests.post(
            f"{BASE_URL}/predict",
            json={"text": text}
        )
        result = response.json()
        print(f"  [{i+1}/{len(texts)}] {result['label']:8s} | conf: {result['confidence']:.4f} | {text[:50]}...")
        time.sleep(0.1)  # small delay to simulate real traffic


def check_metrics():
    """Fetch and display current metrics"""
    response = requests.get(f"{BASE_URL}/metrics")
    m = response.json()

    print(f"\n{'─'*60}")
    print(f"  📊 METRICS")
    print(f"{'─'*60}")
    print(f"  Total predictions:  {m['total_predictions']}")
    print(f"  Baseline dist:      pos={m['baseline_distribution']['positive']:.2f}  neg={m['baseline_distribution']['negative']:.2f}")
    print(f"  Current dist:       pos={m['current_distribution']['positive']:.2f}  neg={m['current_distribution']['negative']:.2f}")
    print(f"  PSI:                {m['psi']}")
    print(f"  Avg confidence:     {m['avg_confidence']}")
    print(f"  Avg text length:    {m['avg_text_length']}")
    print(f"  Status:             {m['status']}")
    print(f"{'─'*60}")
    return m


if __name__ == "__main__":
    print("Starting Drift Simulation\n")

    # Phase 1: Normal
    send_requests(normal_texts, "PHASE 1: Normal Movie Reviews")
    print("\n Checking metrics after normal traffic...")
    m1 = check_metrics()

    print("\n Pausing 2 seconds before drifted traffic...\n")
    time.sleep(2)

    # Phase 2: Drift
    send_requests(drifted_texts, "PHASE 2: Out-of-Domain (Tech/Finance/Politics)")
    print("\n Checking metrics after drifted traffic...")
    m2 = check_metrics()

    # Summary
    print(f"\n{'='*60}")
    print(f"   DRIFT SUMMARY")
    print(f"{'='*60}")
    print(f"  PSI before drift:  {m1['psi']}  ({m1['status']})")
    print(f"  PSI after drift:   {m2['psi']}  ({m2['status']})")
    print(f"  Confidence drop:   {m1['avg_confidence']} → {m2['avg_confidence']}")
    print(f"{'='*60}")