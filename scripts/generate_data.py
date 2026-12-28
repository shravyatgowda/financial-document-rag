"""Generate SYNTHETIC annual reports and a labelled Q&A set.

All companies, figures and risks are fictional. Seeded for reproducibility.
Run:  python scripts/generate_data.py
"""
import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
random.seed(42)

COMPANIES = {
    "Aurelia Holdings": ("diversified holding group", ["Consumer Finance", "Wealth Advisory", "Insurance"]),
    "Brightwave Systems": ("enterprise software vendor", ["Cloud Platform", "Analytics Suite", "Support Services"]),
    "Cedarpoint Logistics": ("freight and warehousing operator", ["Road Freight", "Cold Storage", "Last-Mile Delivery"]),
    "Dunmore Energy": ("regional power utility", ["Solar Generation", "Grid Services", "Gas Distribution"]),
    "Evergreen Foods": ("packaged foods manufacturer", ["Snacks", "Dairy", "Frozen Meals"]),
    "Fairhaven Pharma": ("generic pharmaceutical producer", ["Generics", "Over-the-Counter", "Contract Manufacturing"]),
    "Granite Peak Retail": ("omnichannel retailer", ["Apparel", "Home Goods", "Online Marketplace"]),
    "Harborline Shipping": ("container shipping line", ["Container Freight", "Port Terminals", "Charter Services"]),
}
YEARS = [2023, 2024]
RISKS = [
    "foreign exchange volatility", "rising input costs", "regulatory changes",
    "supply chain disruption", "cybersecurity incidents", "customer concentration",
    "interest rate movements", "talent retention",
]
SECTIONS = ["Overview", "Revenue", "Profitability", "Cash Flow", "Segments", "Risks", "Outlook", "Workforce"]


def money(x):
    return f"${x:,.1f} million"


def build():
    RAW.mkdir(parents=True, exist_ok=True)
    facts = []
    for company, (desc, segs) in COMPANIES.items():
        base = random.uniform(400, 4200)
        for year in YEARS:
            growth = random.uniform(-0.04, 0.14)
            revenue = round(base * (1 + growth * (year - 2023)), 1)
            margin = round(random.uniform(6, 24), 1)
            op_income = round(revenue * margin / 100, 1)
            net_income = round(op_income * random.uniform(0.62, 0.82), 1)
            cfo = round(net_income * random.uniform(1.05, 1.45), 1)
            capex = round(revenue * random.uniform(0.03, 0.09), 1)
            headcount = random.randint(1800, 42000)
            shares = random.sample(range(18, 52), 3)
            total = sum(shares)
            seg_share = [round(s / total * 100) for s in shares]
            top_seg = segs[seg_share.index(max(seg_share))]
            risk_pair = random.sample(RISKS, 2)
            guidance = round(random.uniform(2, 11), 1)
            dividend = round(random.uniform(0.2, 1.8), 2)
            rev_growth = round(random.uniform(-3, 12), 1)

            body = {
                "Overview": f"{company} is a {desc}. This report covers the financial year {year}. The company operates three business lines: {segs[0]}, {segs[1]} and {segs[2]}.",
                "Revenue": f"Total revenue for {company} in {year} was {money(revenue)}. Revenue changed by {rev_growth}% compared with the prior year, driven by pricing and volume in the core business lines.",
                "Profitability": f"In {year}, {company} reported an operating margin of {margin}% and net income of {money(net_income)}. Operating income reached {money(op_income)} for the year.",
                "Cash Flow": f"Cash flow from operations at {company} was {money(cfo)} in {year}. Capital expenditure totalled {money(capex)}. The board declared a dividend of ${dividend} per share.",
                "Segments": f"By revenue contribution in {year}, {segs[0]} accounted for {seg_share[0]}%, {segs[1]} for {seg_share[1]}% and {segs[2]} for {seg_share[2]}%. {top_seg} was the largest segment.",
                "Risks": f"Management identifies {risk_pair[0]} as the principal risk facing {company} in {year}. A secondary risk is {risk_pair[1]}. Mitigation plans are reviewed each quarter by the audit committee.",
                "Outlook": f"{company} expects revenue growth of {guidance}% in the following year. Management guidance assumes stable demand and no major change in the regulatory environment.",
                "Workforce": f"At the end of {year}, {company} employed {headcount:,} people. Training spend and retention programmes continued across all business lines.",
            }
            doc_id = f"{company.lower().replace(' ', '_')}_{year}"
            text = f"# {company} - Annual Report {year}\n\n" + "\n\n".join(f"## {s}\n{body[s]}" for s in SECTIONS) + "\n"
            (RAW / f"{doc_id}.txt").write_text(text, encoding="utf-8")

            def add(kind, section, value, qs):
                facts.append(dict(doc_id=doc_id, company=company, year=year, kind=kind, section=section, value=value, qs=qs))

            add("revenue", "Revenue", money(revenue), [
                f"What was the total revenue of {company} in {year}?",
                f"How much revenue did {company} report for {year}?",
                f"{company} {year} annual revenue figure"])
            add("net_income", "Profitability", money(net_income), [
                f"What was {company}'s net income in {year}?",
                f"How much profit after tax did {company} earn in {year}?",
                f"{company} net income for the year {year}"])
            add("margin", "Profitability", f"{margin}%", [
                f"What operating margin did {company} report in {year}?",
                f"State the {year} operating margin for {company}.",
                f"{company} operating margin {year}"])
            add("cfo", "Cash Flow", money(cfo), [
                f"What was cash flow from operations at {company} in {year}?",
                f"How much operating cash did {company} generate in {year}?",
                f"{company} {year} operating cash flow"])
            add("capex", "Cash Flow", money(capex), [
                f"How much capital expenditure did {company} have in {year}?",
                f"What was {company}'s capex in {year}?",
                f"{company} capital spending {year}"])
            add("headcount", "Workforce", f"{headcount:,}", [
                f"How many people did {company} employ at the end of {year}?",
                f"What was the headcount of {company} in {year}?",
                f"{company} number of employees {year}"])
            add("top_segment", "Segments", top_seg, [
                f"Which was the largest segment of {company} in {year}?",
                f"Which business line contributed the most revenue at {company} in {year}?",
                f"{company} biggest segment {year}"])
            add("top_risk", "Risks", risk_pair[0], [
                f"What is the principal risk for {company} in {year}?",
                f"Which main risk does management of {company} identify for {year}?",
                f"{company} {year} biggest risk factor"])
            add("guidance", "Outlook", f"{guidance}%", [
                f"What revenue growth does {company} expect for the following year after {year}?",
                f"What is the growth guidance given by {company} in its {year} report?",
                f"{company} {year} outlook revenue growth expectation"])

    picked = random.sample(facts, 80)
    with open(ROOT / "data" / "qa_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "company", "year", "gold_chunk_id", "gold_section", "gold_value"])
        for i, ft in enumerate(picked, 1):
            q = random.choice(ft["qs"])
            w.writerow([f"Q{i:03d}", q, ft["company"], ft["year"], f"{ft['doc_id']}::{ft['section']}", ft["section"], ft["value"]])
    print(f"wrote {len(list(RAW.glob('*.txt')))} reports and 80 Q&A pairs")


if __name__ == "__main__":
    build()
