# DeepShield AI

**A Multi-Agent Framework for Phishing Email Investigation**

DeepShield AI is a research project that investigates suspicious emails using specialized analysis agents and combines their findings through a Lead Agent.

## Components

- **Email Agent:** Analyzes email content using trained machine learning and deep learning models.
- **URL Agent:** Extracts and evaluates URLs found in emails.
- **Identity Agent:** Examines email identity and authentication-related signals.
- **Lead Agent:** Coordinates the agents and combines their findings.

## Project Structure

```text
DeepShield-AI/
├── src/
│   ├── email_agent/
│   ├── url_agent/
│   ├── identity_agent/
│   └── lead_agent/
├── experiments/
│   ├── fusion/
│   ├── single_model/
│   └── url_agent/
├── notebooks/
├── reports/
├── requirements.txt
└── README.md
 EOF
