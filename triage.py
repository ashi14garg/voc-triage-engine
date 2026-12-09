import csv
import json
import os
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_ID = "gemini-3.5-flash-lite"


class TriageResult(BaseModel):
    category: str
    urgency: str
    sentiment: str


def load_api_key() -> str:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY) in .env")
    return api_key


def classify_ticket(
    client: genai.Client,
    taxonomy: str,
    feedback_text: str,
    metadata: dict[str, str] | None = None,
) -> TriageResult:
    meta_lines = ""
    if metadata:
        meta_lines = "\n".join(f"- {k}: {v}" for k, v in metadata.items() if v) + "\n"

    prompt = (
        f"Follow the classification taxonomy below.\n"
        f'Return ONLY valid JSON with keys: "category", "urgency", "sentiment".\n\n'
        f"## Taxonomy\n{taxonomy}\n\n"
        f"## Ticket Details\n{meta_lines}"
        f"- feedback_text: {feedback_text}"
    )

    response = None
    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0),
            )
            break
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                wait_s = 15 * (attempt + 1)
                print(f"Rate limit hit (429). Waiting {wait_s}s before retry...", flush=True)
                time.sleep(wait_s)
            elif "503" in msg or "UNAVAILABLE" in msg:
                wait_s = 3 * (2 ** attempt)
                print(f"Model busy (503). Waiting {wait_s}s before retry...", flush=True)
                time.sleep(wait_s)
            elif "Timeout" in msg or "TimedOut" in msg or "timed out" in msg.lower():
                wait_s = 5 * (attempt + 1)
                print(f"Timeout ({msg}). Waiting {wait_s}s before retry...", flush=True)
                time.sleep(wait_s)
            else:
                raise
            if attempt == 4:
                raise

    if response is None:
        raise RuntimeError("No response received from Gemini API.")

    # Pace requests to stay under Free Tier 15 RPM
    time.sleep(4.5)

    raw_text = (response.text or "").strip()
    if raw_text.startswith("```"):
        lines = raw_text.splitlines()
        raw_text = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()

    data = json.loads(raw_text)
    return TriageResult.model_validate(data)


def run_raw_tickets(client: genai.Client, taxonomy: str) -> list[dict[str, str]]:
    input_path = BASE_DIR / "data" / "raw_tickets.csv"
    output_path = BASE_DIR / "data" / "triaged_output.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    with input_path.open("r", encoding="cp1252", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        out_fields = fieldnames + ["category", "urgency", "sentiment"]

        for idx, row in enumerate(reader, start=1):
            ticket_id = row.get("ticket_id", f"row-{idx}")
            print(f"[Raw {idx}] Triaging {ticket_id}...", flush=True)
            pred = classify_ticket(
                client=client,
                taxonomy=taxonomy,
                feedback_text=row.get("feedback_text", ""),
                metadata={
                    "ticket_id": row.get("ticket_id", ""),
                    "date": row.get("date", ""),
                    "channel": row.get("channel", ""),
                    "client_tier": row.get("client_tier", ""),
                },
            )
            enriched = {
                **row,
                "category": pred.category.strip(),
                "urgency": pred.urgency.strip(),
                "sentiment": pred.sentiment.strip(),
            }
            rows.append(enriched)

    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved {len(rows)} triaged tickets to {output_path}", flush=True)
    return rows


def run_evaluation(client: genai.Client, taxonomy: str) -> dict[str, float]:
    eval_path = BASE_DIR / "evals" / "golden_eval_set.csv"

    total = 0
    cat_correct = 0
    urg_correct = 0
    sent_correct = 0

    with eval_path.open("r", encoding="cp1252", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=1):
            ticket_id = row.get("ticket_id", f"eval-{idx}")
            print(f"[Eval {idx}] Evaluating {ticket_id}...", flush=True)
            pred = classify_ticket(
                client=client,
                taxonomy=taxonomy,
                feedback_text=row.get("feedback_text", ""),
                metadata={"ticket_id": row.get("ticket_id", "")},
            )

            expected_cat = row.get("expected_category", "").strip().lower()
            expected_urg = row.get("expected_urgency", "").strip().lower()
            expected_sent = row.get("expected_sentiment", "").strip().lower()

            if pred.category.strip().lower() == expected_cat:
                cat_correct += 1
            if pred.urgency.strip().lower() == expected_urg:
                urg_correct += 1
            if pred.sentiment.strip().lower() == expected_sent:
                sent_correct += 1
            total += 1

    if total == 0:
        accuracies = {"category": 0.0, "urgency": 0.0, "sentiment": 0.0, "overall": 0.0}
    else:
        cat_acc = round((cat_correct / total) * 100, 1)
        urg_acc = round((urg_correct / total) * 100, 1)
        sent_acc = round((sent_correct / total) * 100, 1)
        overall_acc = round(((cat_correct + urg_correct + sent_correct) / (total * 3)) * 100, 1)
        accuracies = {
            "category": cat_acc,
            "urgency": urg_acc,
            "sentiment": sent_acc,
            "overall": overall_acc,
        }

    print(f"Category Accuracy:  {accuracies['category']:.1f}%", flush=True)
    print(f"Urgency Accuracy:   {accuracies['urgency']:.1f}%", flush=True)
    print(f"Sentiment Accuracy: {accuracies['sentiment']:.1f}%", flush=True)
    return accuracies


def generate_dashboard(triaged_rows: list[dict[str, str]], accuracies: dict[str, float]) -> None:
    html_path = BASE_DIR / "docs" / "index.html"
    html_path.parent.mkdir(parents=True, exist_ok=True)

    category_counts = Counter(r.get("category", "Unknown") or "Unknown" for r in triaged_rows)
    urgency_counts = Counter(r.get("urgency", "Unknown") or "Unknown" for r in triaged_rows)

    dashboard_data = {
        "totalTickets": len(triaged_rows),
        "categories": dict(category_counts),
        "urgencies": dict(urgency_counts),
        "accuracies": accuracies,
    }

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>VoC Triage Dashboard</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #f4f6f9;
      color: #1e293b;
      padding: 2rem;
    }}
    .container {{ max-width: 1100px; margin: 0 auto; }}
    h1 {{ font-size: 1.75rem; margin-bottom: 1.5rem; }}
    .kpis {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 1rem;
      margin-bottom: 1.5rem;
    }}
    .card {{
      background: #ffffff;
      border-radius: 12px;
      padding: 1.25rem;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08);
    }}
    .kpi-label {{ font-size: 0.85rem; color: #64748b; margin-bottom: 0.4rem; }}
    .kpi-value {{ font-size: 1.8rem; font-weight: 700; color: #0f172a; }}
    .kpi-sub {{ font-size: 0.8rem; color: #475569; margin-top: 0.35rem; }}
    .charts {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 1.25rem;
    }}
    .chart-title {{ font-size: 1rem; font-weight: 600; margin-bottom: 0.75rem; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>VoC Triage &amp; Evaluation Dashboard</h1>

    <div class="kpis">
      <div class="card">
        <div class="kpi-label">Total Triaged Tickets</div>
        <div class="kpi-value" id="totalTickets">0</div>
      </div>
      <div class="card">
        <div class="kpi-label">Overall Eval Accuracy</div>
        <div class="kpi-value" id="overallAcc">0.0%</div>
        <div class="kpi-sub" id="accBreakdown"></div>
      </div>
    </div>

    <div class="charts">
      <div class="card">
        <div class="chart-title">Category Breakdown</div>
        <canvas id="categoryChart"></canvas>
      </div>
      <div class="card">
        <div class="chart-title">Urgency Split</div>
        <canvas id="urgencyChart"></canvas>
      </div>
      <div class="card">
        <div class="chart-title">Eval Accuracy by Dimension (%)</div>
        <canvas id="accuracyChart"></canvas>
      </div>
    </div>
  </div>

  <script>
    const DATA = {json.dumps(dashboard_data)};

    document.getElementById("totalTickets").textContent = DATA.totalTickets;
    document.getElementById("overallAcc").textContent = `${{DATA.accuracies.overall.toFixed(1)}}%`;
    document.getElementById("accBreakdown").textContent =
      `Cat: ${{DATA.accuracies.category.toFixed(1)}}% · Urg: ${{DATA.accuracies.urgency.toFixed(1)}}% · Sent: ${{DATA.accuracies.sentiment.toFixed(1)}}%`;

    const palette = ["#2563eb", "#0d9488", "#f59e0b", "#ef4444", "#8b5cf6", "#ec4899"];

    new Chart(document.getElementById("categoryChart"), {{
      type: "bar",
      data: {{
        labels: Object.keys(DATA.categories),
        datasets: [{{
          label: "Tickets",
          data: Object.values(DATA.categories),
          backgroundColor: palette
        }}]
      }},
      options: {{
        responsive: true,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{ y: {{ beginAtZero: true, ticks: {{ precision: 0 }} }} }}
      }}
    }});

    new Chart(document.getElementById("urgencyChart"), {{
      type: "doughnut",
      data: {{
        labels: Object.keys(DATA.urgencies),
        datasets: [{{
          data: Object.values(DATA.urgencies),
          backgroundColor: ["#ef4444", "#f59e0b", "#10b981", "#64748b"]
        }}]
      }},
      options: {{ responsive: true }}
    }});

    new Chart(document.getElementById("accuracyChart"), {{
      type: "bar",
      data: {{
        labels: ["Category", "Urgency", "Sentiment"],
        datasets: [{{
          label: "Accuracy (%)",
          data: [
            DATA.accuracies.category,
            DATA.accuracies.urgency,
            DATA.accuracies.sentiment
          ],
          backgroundColor: ["#2563eb", "#f59e0b", "#0d9488"]
        }}]
      }},
      options: {{
        responsive: true,
        plugins: {{ legend: {{ display: false }} }},
        scales: {{ y: {{ beginAtZero: true, max: 100 }} }}
      }}
    }});
  </script>
</body>
</html>
"""
    html_path.write_text(html_content, encoding="utf-8")
    print(f"Generated dashboard at {html_path}", flush=True)


def main() -> None:
    api_key = load_api_key()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=90000),
    )
    taxonomy = (BASE_DIR / "prompts" / "taxonomy_v1.md").read_text(encoding="utf-8")

    triaged_path = BASE_DIR / "data" / "triaged_output.csv"
    if triaged_path.exists():
        print(f"Reusing existing {triaged_path}...", flush=True)
        with triaged_path.open("r", encoding="utf-8", newline="") as f:
            triaged_rows = list(csv.DictReader(f))
    else:
        triaged_rows = run_raw_tickets(client, taxonomy)

    accuracies = run_evaluation(client, taxonomy)
    generate_dashboard(triaged_rows, accuracies)


if __name__ == "__main__":
    main()