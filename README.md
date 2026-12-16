# MedShield AI

**A hackathon prototype for exploring a connected health dashboard.**

MedShield AI brings sample vital signs, a demo risk assessment, report review, medicine tracking, wearable-style readings, and a health coach into one React interface.

<p align="center">
  <img src="docs/images/medshield-dashboard.svg" alt="MedShield AI dashboard preview showing simulated vitals and health trend charts" width="100%" />
</p>

## Prototype workflow image

![Six-screen MedShield AI workflow concept](docs/images/medshield-workflow.png)

This separate concept image shows the broader six-screen workflow. Some labels in the illustration describe intended or illustrative capabilities; the current React demo uses simulated readings and local demo behavior. See **What it demonstrates** for what is implemented.

> **Prototype notice:** All patient information and readings are synthetic. This project is for demonstration and learning only. It is not a medical device, clinical service, or secure health record system.

## What it demonstrates

| Area | Demo behavior |
| --- | --- |
| Live vitals | Simulated heart rate, SpO₂, blood pressure, and temperature with trend charts and a crisis alert toggle. |
| Risk assessment | A sample questionnaire and hand-written scoring rules, with example coaching text. |
| Lab reports | A report review flow using fixed sample text. Uploaded files are not actually scanned or parsed. |
| Medicine tracker | Add, edit, and mark sample doses in the current browser session. |
| Wearable view | Select a sample device and view generated readings. No real wearable is connected. |
| AI coach | Shows fallback demo guidance. An optional direct Anthropic request is present in the code. |
| Activity log | Displays events from the current app session. |

## Intended uses

- Present the hackathon concept and walk through its main screens.
- Explore how health information could be grouped in a patient-facing dashboard.
- Prototype sample workflows for vital trends, risk questionnaires, reports, medicines, and wearable readings.
- Use as a starting point for a properly reviewed, secure health software project.

It should not be used to diagnose, monitor, or treat a person, or to make clinical decisions.

## Run the demo

Requirements: Node.js and npm.

```bash
git clone https://github.com/Deepak8987/ai-doc.git
cd ai-doc
npm install
npm start
```

The app opens at `http://localhost:3000`. No API key is needed for the built-in demo flows.

### Demo accounts

| Role | Email | Password |
| --- | --- | --- |
| Patient | `patient@demo.com` | `patient123` |
| Doctor | `doctor@demo.com` | `doctor123` |

These credentials are hard-coded for the public demo. They do not provide real authentication.

### Quick walkthrough

1. Sign in with either demo account.
2. On **Live Vitals**, use **Simulate Crisis** to see the sample alert state.
3. Open **Risk Score** to step through the example questionnaire.
4. Open **Lab Reports** and choose **Load Demo** to see the fixed sample report flow.
5. In **Medicines**, try marking a sample dose as taken or skipped.
6. In **Wearable**, select a listed device to see generated readings.

## Project structure

```text
public/
  index.html       App shell and page metadata
src/
  App.jsx          Screens, demo data, and interactions
  index.js         React entry point
docs/
  images/
    medshield-dashboard.svg   README dashboard preview
```

## Technology

- React 18
- Create React App (`react-scripts`)
- Recharts for the trend charts

## Security and clinical limits

- Login is a local demo check; there is no server, user database, or production-grade authentication.
- The risk score is a heuristic demonstration, not a trained or validated clinical model.
- Vitals and wearable readings are generated sample values.
- The report screen uses canned sample text instead of real OCR.
- App state and the activity log live only in the browser session.
- The optional Anthropic call is made directly from the browser. Create React App embeds `REACT_APP_*` values in the public bundle, so a real key would be exposed. Do not set a real key in a public build. A server-side proxy and security review are needed before any real integration.
- Do not enter or upload real patient information.

## License

No license is currently included. Ask the project owner before reusing this code outside the repository.
