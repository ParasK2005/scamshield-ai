import re
from typing import Any, Dict, List, Optional
import cv2
import easyocr
import numpy as np


# Initialize EasyOCR once when the module loads
try:
    _OCR_READER: Optional[easyocr.Reader] = easyocr.Reader(["en"], gpu=False)
except Exception:
    _OCR_READER = None


HIGH_RISK_KEYWORDS = {
    "urgent": 14,
    "immediately": 14,
    "suspended": 16,
    "blocked": 15,
    "kyc": 16,
    "verify now": 16,
    "update pan": 18,
    "aadhaar": 14,
    "otp": 20,
    "pin": 18,
    "cvv": 22,
    "password": 16,
    "lottery": 20,
    "winner": 18,
    "prize": 16,
    "refund": 12,
    "cashback": 12,
    "click here": 14,
    "bit.ly": 16,
    "tinyurl": 16,
}

OFFICIAL_CUES = {
    "gov.in": 20,
    "nic.in": 20,
    "rbi.org.in": 22,
    "npci.org.in": 20,
    "https://": 10,
    "transaction id": 10,
    "utr": 12,
    "reference no": 10,
    "official": 8,
}

SUSPICIOUS_URL_PATTERNS = [
    r"https?://[^\s]+",
    r"\b[a-zA-Z0-9.-]+\.(?:xyz|top|tk|ml|ga|cf|gq|click|loan|icu|ru)\b",
    r"\b\d{1,3}(?:\.\d{1,3}){3}\b",
]


def _preprocess_image(image_bytes: bytes) -> Optional[np.ndarray]:
    """Decode uploaded image bytes and enhance contrast for OCR."""
    np_arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _extract_text_from_image(processed_img: np.ndarray) -> Dict[str, Any]:
    """Extract text and average confidence score using EasyOCR."""
    if _OCR_READER is None:
        return {
            "extracted_text": "",
            "ocr_confidence": 0.0,
            "ocr_available": False,
        }

    results = _OCR_READER.readtext(processed_img)
    if not results:
        return {
            "extracted_text": "",
            "ocr_confidence": 0.0,
            "ocr_available": True,
        }

    lines: List[str] = []
    confidences: List[float] = []

    for _, text, conf in results:
        cleaned = text.strip()
        if cleaned:
            lines.append(cleaned)
            confidences.append(float(conf))

    combined_text = " ".join(lines)
    avg_conf = round(sum(confidences) / len(confidences), 3) if confidences else 0.0

    return {
        "extracted_text": combined_text,
        "ocr_confidence": avg_conf,
        "ocr_available": True,
    }


def _build_preventive_steps(threat_level: str, flags: List[str]) -> List[str]:
    """Generate actionable preventive steps based on threat severity and flags."""
    steps: List[str] = []

    if threat_level == "HIGH":
        steps.extend([
            "Do NOT click any links, scan QR codes, or call phone numbers shown in the image.",
            "Never share OTPs, UPI PINs, passwords, CVV, or Aadhaar/PAN details based on this image.",
            "Verify the request independently using the official app, website, or customer support.",
            "Block/report the sender, and report financial fraud on Helpline 1930 or cybercrime.gov.in if money or credentials were shared.",
        ])
    elif threat_level == "MEDIUM":
        steps.extend([
            "Treat this image or claim with caution until verified through an official source.",
            "Check exact spelling of domains, sender handles, and transaction/reference IDs.",
            "Avoid making payments or sharing sensitive data based solely on a screenshot.",
        ])
    else:
        steps.extend([
            "No strong scam triggers were detected in the visible text, but still verify the sender before acting.",
            "Keep two-factor authentication (2FA) enabled on important accounts.",
        ])

    if any("URL" in f or "domain" in f.lower() for f in flags):
        steps.append("Inspect full links carefully for lookalike spellings, extra hyphens, or unusual extensions.")

    if any("OTP" in f or "PIN" in f or "CVV" in f or "KYC" in f for f in flags):
        steps.append("Legitimate banks, payment apps, and government bodies do not ask for OTPs or urgent KYC via random messages/images.")

    return list(dict.fromkeys(steps))


def analyze_image_fraud(image_bytes: bytes) -> Dict[str, Any]:
    """Analyze an image and return fraud score, official score, indicators, and preventive steps."""
    processed = _preprocess_image(image_bytes)
    if processed is None:
        return {
            "status": "error",
            "message": "Invalid or corrupted image file.",
            "fraud_score": 0.0,
            "official_score": 0.0,
            "threat_level": "UNKNOWN",
            "extracted_text": "",
            "ocr_confidence": 0.0,
            "suspicious_indicators": ["Unreadable image format"],
            "official_indicators": [],
            "preventive_actions": [
                "Upload a clear PNG, JPG, or JPEG image and try again."
            ],
        }

    ocr_data = _extract_text_from_image(processed)
    text = ocr_data["extracted_text"]
    lower_text = text.lower()

    fraud_points = 0.0
    official_points = 0.0
    suspicious_indicators: List[str] = []
    official_indicators: List[str] = []

    for keyword, weight in HIGH_RISK_KEYWORDS.items():
        if keyword in lower_text:
            fraud_points += weight
            suspicious_indicators.append(f"Suspicious keyword/phrase: '{keyword}'")

    for pattern in SUSPICIOUS_URL_PATTERNS:
        matches = re.findall(pattern, lower_text)
        if matches:
            fraud_points += 14 * min(len(matches), 2)
            for m in matches[:3]:
                suspicious_indicators.append(f"Detected link/address in image: '{m}'")

    for cue, weight in OFFICIAL_CUES.items():
        if cue in lower_text:
            official_points += weight
            official_indicators.append(f"Official/verification cue: '{cue}'")

    if suspicious_indicators:
        official_points = max(0.0, official_points - 15.0)

    fraud_score = round(min(100.0, fraud_points), 1)
    official_score = round(min(100.0, official_points), 1)

    if fraud_score >= 60.0:
        threat_level = "HIGH"
    elif fraud_score >= 25.0:
        threat_level = "MEDIUM"
    else:
        threat_level = "LOW"

    preventive_actions = _build_preventive_steps(threat_level, suspicious_indicators)

    return {
        "status": "success",
        "fraud_score": fraud_score,
        "official_score": official_score,
        "score_breakdown": {
            "fraud_probability_pct": fraud_score,
            "official_authenticity_pct": official_score,
            "neutral_pct": round(max(0.0, 100.0 - max(fraud_score, official_score)), 1),
        },
        "threat_level": threat_level,
        "extracted_text": text,
        "ocr_confidence": ocr_data["ocr_confidence"],
        "suspicious_indicators": suspicious_indicators,
        "official_indicators": official_indicators,
        "preventive_actions": preventive_actions,
    }