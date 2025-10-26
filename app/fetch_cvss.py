import requests
import pandas as pd
from tqdm import tqdm

# === Step 1: Define attack keywords from your dataset ===
attack_types = [
    "DoS", "DDoS", "PortScan", "Brute Force", 
    "Web Attack", "Bot", "Infiltration", "Heartbleed","Injection",
    "Cross-Site Scripting", "Malware", "Ransomware", "Spyware",
    "Trojan", "Worm", "Virus", "Phishing",
    "Backdoor", "Exploit", "Keylogger", "Rootkit",
    "SQL Injection", "XSS", "Zero-Day",
    "Man-in-the-Middle", "Session Hijacking", "DNS Spoofing",
    "ARP Spoofing", "Password Attack", "Data Breach",
    "Eavesdropping", "Privilege Escalation", "Cryptojacking"
    "Watering Hole", "Drive-by Download", "Malvertising",
    "Supply Chain Attack", "Insider Threat", "Social Engineering",
    "Credential Stuffing", "Click Fraud", "Ad Fraud",
    "Cryptomining", "Fileless Malware"
]

# === Step 2: Function to query NVD ===
def get_cvss_for_keyword(keyword, max_pages=2):
    base_url = "https://services.nvd.nist.gov/rest/json/cves/2.0"
    scores = []

    for start in range(0, max_pages):
        params = {"keywordSearch": keyword, "startIndex": start * 200}
        try:
            resp = requests.get(base_url, params=params, timeout=10)
            if resp.status_code != 200:
                continue
            data = resp.json()
            for item in data.get("vulnerabilities", []):
                metrics = item.get("cve", {}).get("metrics", {})
                cvss = None
                # Extract CVSS v3.1 or v3.0 base score
                if "cvssMetricV31" in metrics:
                    cvss = metrics["cvssMetricV31"][0]["cvssData"]["baseScore"]
                elif "cvssMetricV30" in metrics:
                    cvss = metrics["cvssMetricV30"][0]["cvssData"]["baseScore"]
                elif "cvssMetricV2" in metrics:
                    cvss = metrics["cvssMetricV2"][0]["cvssData"]["baseScore"]
                if cvss:
                    scores.append(cvss)
        except Exception:
            continue

    return scores

# === Step 3: Collect real CVSS averages ===
cvss_map = {}
for attack in tqdm(attack_types, desc="Fetching CVSS from NVD"):
    scores = get_cvss_for_keyword(attack)
    if scores:
        cvss_map[attack] = round(sum(scores) / len(scores), 2)
    else:
        cvss_map[attack] = None

# === Step 4: Save for later use ===
df_map = pd.DataFrame(list(cvss_map.items()), columns=["Attack", "Average_CVSS"])
df_map.to_csv("./../data/cvss_mapping.csv", index=False)
print("✅ Saved real CVSS mapping to data/cvss_mapping.csv")
print(df_map)
