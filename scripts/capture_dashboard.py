"""Generate an actual screenshot of the running Streamlit dashboard."""
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch()
    page=browser.new_page(viewport={"width":1440,"height":1000},device_scale_factor=1)
    page.goto("http://127.0.0.1:8501",wait_until="domcontentloaded",timeout=60000)
    page.get_by_text("Financial Risk Monitoring",exact=False).first.wait_for(timeout=90000)
    page.get_by_text("Transactions scored",exact=True).first.wait_for(timeout=90000)
    Path("artifacts").mkdir(exist_ok=True)
    page.screenshot(path="artifacts/dashboard.png",full_page=True)
    browser.close()
