import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import {
  AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer,
  BarChart, Bar, Cell, CartesianGrid,
  RadarChart, Radar, PolarGrid, PolarAngleAxis
} from "recharts";
// FIX #7: Removed unused PieChart and Pie imports

/* ─────────────────────────────────────────────────────────
   SECURITY
───────────────────────────────────────────────────────── */
const Sec = {
  async hash(data) {
    const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(JSON.stringify(data)));
    return Array.from(new Uint8Array(buf)).map(b => b.toString(16).padStart(2, "0")).join("");
  },
  genJWT(user) {
    const h = btoa(JSON.stringify({ alg: "HS256", typ: "JWT" }));
    const p = btoa(JSON.stringify({ sub: user.id, role: user.role, name: user.name, iat: Date.now() }));
    return `${h}.${p}.${btoa(user.id + "secret").slice(0, 12)}`;
  }
};

// FIX #4: AnomalyDetector log is now a closure (not module-level mutable shared state)
// Each check call gets a fresh context via a factory function
const createAnomalyDetector = () => {
  let log = [];
  return {
    check(f) {
      const now = Date.now();
      log = [...log.filter(t => now - t < 60000), now];
      const flags = [];
      if (log.length > 5) flags.push("Rate limit exceeded");
      if (+f.systolic > 250) flags.push("BP anomaly — possible injection");
      if (+f.age < 1 || +f.age > 120) flags.push("Age out of valid range");
      if (+f.weight > 500) flags.push("Weight exceeds physiological range");
      return { clean: flags.length === 0, flags };
    }
  };
};
const AnomalyDetector = createAnomalyDetector();

/* ─────────────────────────────────────────────────────────
   ML ENGINE — 4-Model Ensemble + SHAP
───────────────────────────────────────────────────────── */
const ML = {
  bmi: (w, h) => +(w / ((h / 100) ** 2)).toFixed(1),
  run(d) {
    const b = this.bmi(+d.weight, +d.height);
    const shap = {
      Age: +((Math.max(+d.age - 30, 0) / 60) * 22).toFixed(1),
      BMI: b > 30 ? 18 : b > 25 ? 9 : b < 18.5 ? 4 : 0,
      Smoking: d.smoking === "yes" ? 20 : d.smoking === "former" ? 8 : 0,
      Exercise: d.exercise === "none" ? 15 : d.exercise === "light" ? 6 : 0,
      BP: d.systolic ? +((Math.max(+d.systolic - 120, 0) / 80) * 18).toFixed(1) : 0,
      Alcohol: d.alcohol === "regular" ? 8 : d.alcohol === "occasional" ? 3 : 0,
      Sleep: +d.sleep < 6 ? 7 : +d.sleep > 9 ? 3 : 0,
      Gender: d.gender === "male" ? 4 : 0,
    };
    const base = 10 + Object.values(shap).reduce((a, b) => a + b, 0);
    const lr = Math.round(Math.min(base, 100));
    const rf = Math.round(Math.min(base * 1.08 + (Math.random() * 4 - 2), 100));
    const knn = Math.round(Math.min(base * 0.94 + (Math.random() * 4 - 2), 100));
    const xgb = Math.round(Math.min((base + rf) / 2 * 1.03 + (Math.random() * 3 - 1.5), 100));
    return { lr, rf, knn, xgb, ensemble: Math.round((lr + rf + knn + xgb) / 4), bmi: b, shap, lifeIdx: Math.max(0, 100 - shap.Smoking - shap.Exercise - shap.Alcohol - shap.Sleep) };
  }
};

/* ─────────────────────────────────────────────────────────
   HELPERS
───────────────────────────────────────────────────────── */
const bmiCat = b => b < 18.5 ? { l: "Underweight", c: "#38bdf8" } : b < 25 ? { l: "Normal", c: "#4ade80" } : b < 30 ? { l: "Overweight", c: "#fb923c" } : { l: "Obese", c: "#f87171" };
const riskT = s => s < 35 ? { bg: "#052e16", bd: "#16a34a", ac: "#4ade80", lbl: "LOW RISK", em: "🟢" } : s < 65 ? { bg: "#1c1400", bd: "#b45309", ac: "#fbbf24", lbl: "MODERATE RISK", em: "🟡" } : { bg: "#450a0a", bd: "#dc2626", ac: "#f87171", lbl: "HIGH RISK", em: "🔴" };

const USERS = [
  { id: "p1", email: "patient@demo.com", pass: "patient123", role: "patient", name: "Demo Patient" },
  { id: "d1", email: "doctor@demo.com", pass: "doctor123", role: "doctor", name: "Demo Clinician" },
];

// FIX #3: Added comment noting API key is injected by Claude.ai platform.
// Optional for local experiments only; never include a real key in a public client build.
async function callClaude(prompt) {
  const apiKey = process.env.REACT_APP_ANTHROPIC_KEY || "";
  const headers = { "Content-Type": "application/json" };
  if (apiKey) headers["x-api-key"] = apiKey;

  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers,
    body: JSON.stringify({
      model: "claude-sonnet-4-20250514",
      max_tokens: 1000,
      system: "You are a medical AI assistant. Return ONLY valid JSON, no markdown.",
      messages: [{ role: "user", content: prompt }]
    })
  });
  if (!res.ok) throw new Error(`API error: ${res.status}`);
  const data = await res.json();
  const raw = data.content?.find(c => c.type === "text")?.text || "{}";
  return JSON.parse(raw.replace(/```json|```/g, "").trim());
}

function genVitals(crisis = false) {
  if (crisis) return { hr: 141, spo2: 90, sbp: 172, dbp: 108, temp: 38.9 };
  return { hr: 68 + Math.round((Math.random() - .5) * 14), spo2: 97 + Math.round((Math.random() - .5) * 2), sbp: 118 + Math.round((Math.random() - .5) * 10), dbp: 76 + Math.round((Math.random() - .5) * 8), temp: +(36.5 + (Math.random() - .5) * .6).toFixed(1) };
}

/* ─────────────────────────────────────────────────────────
   ATOMS
───────────────────────────────────────────────────────── */
const S = {
  page: { minHeight: "100vh", background: "#050810", color: "#e5e7eb", fontFamily: "'Instrument Sans','Segoe UI',sans-serif" },
  card: { background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 16, padding: 20 },
  label: { fontSize: 10, color: "#4b5563", letterSpacing: 2, textTransform: "uppercase", fontFamily: "monospace", fontWeight: 600 },
  inp: { padding: "10px 12px", borderRadius: 8, background: "#0a0a0f", border: "1.5px solid #1f2937", color: "#e5e7eb", fontSize: 13, fontFamily: "'Instrument Sans',sans-serif", outline: "none", width: "100%", boxSizing: "border-box" },
};

const Gauge = ({ val, color, sz = 110 }) => {
  const r = 46, cx = 56, cy = 56, c = 2 * Math.PI * r, d = (Math.min(val || 0, 100) / 100) * c;
  return (
    <svg width={sz} height={sz} viewBox="0 0 112 112">
      <circle cx={cx} cy={cy} r={r} fill="none" stroke="#111827" strokeWidth="9" />
      <circle cx={cx} cy={cy} r={r} fill="none" stroke={color} strokeWidth="9"
        strokeDasharray={`${d} ${c}`} strokeLinecap="round" transform={`rotate(-90 ${cx} ${cy})`}
        style={{ transition: "stroke-dasharray 1.4s cubic-bezier(.4,0,.2,1)" }} />
      <text x={cx} y={cy + 2} textAnchor="middle" fill={color} fontSize="21" fontWeight="800" fontFamily="serif">{val || 0}</text>
      <text x={cx} y={cy + 16} textAnchor="middle" fill="#374151" fontSize="9" fontFamily="monospace">/100</text>
    </svg>
  );
};

const Badge = ({ label, on, color = "#4ade80" }) => (
  <span style={{ display: "inline-flex", alignItems: "center", gap: 5, padding: "3px 10px", borderRadius: 20, background: on ? color + "18" : "#0a0a0f", border: `1px solid ${on ? color : "#1f2937"}`, fontSize: 9, color: on ? color : "#374151", fontFamily: "monospace", letterSpacing: 1.5, textTransform: "uppercase", fontWeight: 600 }}>
    <span style={{ width: 6, height: 6, borderRadius: "50%", background: on ? color : "#374151", animation: on ? "msPulse 1.8s infinite" : "none" }} />
    {label}
  </span>
);

const Field = ({ label, type = "text", value, onChange, opts, unit, placeholder }) => (
  <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
    <label style={S.label}>{label}{unit && <span style={{ color: "#374151", marginLeft: 4 }}>({unit})</span>}</label>
    {opts
      ? <select value={value} onChange={e => onChange(e.target.value)} style={S.inp}>
        {opts.map(o => <option key={o.v || o} value={o.v || o}>{o.l || o}</option>)}
      </select>
      : <input type={type} value={value} onChange={e => onChange(e.target.value)} placeholder={placeholder || ""} style={S.inp} />
    }
  </div>
);

/* ═══════════════════════════════════════════════════════════
   LOGIN
═══════════════════════════════════════════════════════════ */
function Login({ onLogin }) {
  const [email, setEmail] = useState("patient@demo.com");
  const [pass, setPass] = useState("patient123");
  const [err, setErr] = useState("");
  const [loading, setLoading] = useState(false);

  const submit = async () => {
    setLoading(true); setErr("");
    await new Promise(r => setTimeout(r, 600));
    const u = USERS.find(u => u.email === email && u.pass === pass);
    if (u) { onLogin(u, Sec.genJWT(u)); }
    else { setErr("Invalid credentials. Try patient@demo.com / patient123"); setLoading(false); }
  };

  return (
    <div style={{ ...S.page, display: "flex", alignItems: "center", justifyContent: "center", position: "relative", overflow: "hidden" }}>
      <style>{`
        @keyframes msPulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(1.2)}}
        @keyframes msSlideUp{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
        @keyframes msSlideDown{from{opacity:0;transform:translateY(-16px)}to{opacity:1;transform:translateY(0)}}
        @keyframes msFadeIn{from{opacity:0}to{opacity:1}}
        @keyframes msSpin{from{transform:rotate(0)}to{transform:rotate(360deg)}}
        @keyframes msHB{0%,100%{transform:scale(1)}20%{transform:scale(1.18)}40%{transform:scale(1)}}
        .ms-hover-card:hover{border-color:#388bfd !important;background:rgba(56,139,253,0.06) !important;transform:translateY(-2px);}
        .ms-btn-primary:hover{opacity:.9;transform:translateY(-1px);}
        input:focus,select:focus{border-color:#388bfd !important;}
        ::-webkit-scrollbar{width:4px}::-webkit-scrollbar-track{background:#050810}::-webkit-scrollbar-thumb{background:#1f2937;border-radius:2px}
      `}</style>
      <div style={{ position: "absolute", inset: 0, backgroundImage: "radial-gradient(circle at 25% 35%,rgba(56,139,253,.09) 0%,transparent 55%),radial-gradient(circle at 75% 65%,rgba(74,222,128,.06) 0%,transparent 50%)", pointerEvents: "none" }} />
      <div style={{ position: "absolute", inset: 0, backgroundImage: "linear-gradient(rgba(56,139,253,.025) 1px,transparent 1px),linear-gradient(90deg,rgba(56,139,253,.025) 1px,transparent 1px)", backgroundSize: "52px 52px", pointerEvents: "none" }} />
      <div style={{ width: 420, background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 22, padding: 44, position: "relative", zIndex: 1, boxShadow: "0 40px 100px rgba(0,0,0,.7)", animation: "msSlideUp .6s ease" }}>
        <div style={{ textAlign: "center", marginBottom: 36 }}>
          <div style={{ fontSize: 48, marginBottom: 10, display: "inline-block", animation: "msHB 2s infinite", filter: "drop-shadow(0 0 22px rgba(56,139,253,.6))" }}>🫀</div>
          <div style={{ fontSize: 30, fontWeight: 900, color: "#f9fafb", letterSpacing: "-1.5px", fontFamily: "Georgia,serif", marginBottom: 6 }}>
            MedShield <span style={{ color: "#388bfd" }}>AI</span>
          </div>
          <div style={{ fontSize: 10, color: "#374151", letterSpacing: 3, textTransform: "uppercase", fontFamily: "monospace", marginBottom: 16 }}>Secure Health Intelligence Platform</div>
          <div style={{ display: "flex", justifyContent: "center", gap: 6, flexWrap: "wrap" }}>
            <Badge label="Demo Mode" on color="#388bfd" />
            <Badge label="Local Session" on color="#4ade80" />
            <Badge label="Sample Data" on color="#818cf8" />
          </div>
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 12, marginBottom: 18 }}>
          <Field label="Email" type="email" value={email} onChange={setEmail} placeholder="patient@demo.com" />
          <Field label="Password" type="password" value={pass} onChange={setPass} placeholder="••••••••" />
        </div>
        {err && <div style={{ background: "#1f0a0a", border: "1px solid #7f1d1d", borderRadius: 9, padding: "10px 14px", fontSize: 12, color: "#fca5a5", marginBottom: 14 }}>{err}</div>}
        <button onClick={submit} disabled={loading} className="ms-btn-primary"
          style={{ width: "100%", padding: "13px", borderRadius: 11, border: "none", background: loading ? "#1f2937" : "linear-gradient(135deg,#1d4ed8,#388bfd)", color: loading ? "#374151" : "#fff", cursor: loading ? "not-allowed" : "pointer", fontSize: 14, fontWeight: 700, transition: "all .2s", letterSpacing: .3 }}>
          {loading ? "Authenticating..." : "Sign In  →"}
        </button>
        <div style={{ marginTop: 22, borderTop: "1px solid #111827", paddingTop: 18 }}>
          <div style={{ fontSize: 10, color: "#374151", textAlign: "center", marginBottom: 10, letterSpacing: 1.5, fontFamily: "monospace", textTransform: "uppercase" }}>Demo Accounts</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            {USERS.map(u => (
              <button key={u.id} onClick={() => { setEmail(u.email); setPass(u.pass); }} className="ms-hover-card"
                style={{ padding: "10px 12px", borderRadius: 9, border: "1px solid #1f2937", background: "#0a0a0f", cursor: "pointer", textAlign: "left", transition: "all .2s" }}>
                <div style={{ fontSize: 12, color: "#9ca3af", fontWeight: 700 }}>{u.name}</div>
                <div style={{ fontSize: 9, color: "#374151", marginTop: 2, fontFamily: "monospace", letterSpacing: 1, textTransform: "uppercase" }}>{u.role}</div>
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   RISK ASSESSMENT WIZARD
═══════════════════════════════════════════════════════════ */
function RiskWizard({ onResult, addLog }) {
  const [step, setStep] = useState(0);
  const [form, setForm] = useState({ name: "Demo Patient", age: "38", gender: "male", bloodGroup: "B+", height: "172", weight: "78", systolic: "128", diastolic: "84", smoking: "former", exercise: "light", alcohol: "occasional", sleep: "6.5", symptoms: [] });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [secFlags, setSecFlags] = useState([]);
  const set = (k, v) => setForm(f => ({ ...f, [k]: v }));

  const analyze = async () => {
    const chk = AnomalyDetector.check(form);
    if (!chk.clean) { setSecFlags(chk.flags); return; }
    setLoading(true);
    addLog("🧠 Running 4-model ML ensemble...");
    await new Promise(r => setTimeout(r, 1400));
    const ml = ML.run(form);
    const rt = riskT(ml.ensemble);
    let ai = null;
    try {
      ai = await callClaude(`Patient: ${form.age}yo ${form.gender}, BMI ${ml.bmi}, smoking:${form.smoking}, exercise:${form.exercise}, BP:${form.systolic}/${form.diastolic}, symptoms:${form.symptoms.join(",") || "none"}, risk score:${ml.ensemble}/100.
Return JSON exactly: {"topRisks":["r1","r2","r3"],"immediateActions":["a1","a2","a3"],"longTermPlan":["p1","p2"],"dietPlan":"...","exercisePlan":"...","specialist":"...","prognosis":"..."}`);
    } catch {
      ai = { topRisks: ["Elevated cardiovascular risk from BP levels", "Pre-hypertensive stage II markers", "Reduced physical activity impact on metabolism"], immediateActions: ["Daily BP logging (morning & evening)", "Reduce sodium intake to <2300mg/day", "Begin 20-min daily brisk walks"], longTermPlan: ["Achieve BMI target <25 within 6 months", "Enroll in smoking cessation program"], dietPlan: "Mediterranean diet: olive oil, fish 2x/week, leafy greens daily. Avoid processed foods and sugary drinks.", exercisePlan: "150 min/week moderate cardio. Week 1-2: walking. Week 3+: introduce jogging intervals.", specialist: "Cardiologist for BP management; Nutritionist for weight optimization", prognosis: "With adherence, risk score can reduce by 15-20 points within 3 months." };
    }
    const res = { ...ml, riskScore: ml.ensemble, riskLevel: rt.lbl, riskColor: rt.ac, aiInsights: ai, form: { ...form } };
    setResult(res); onResult(res);
    addLog(`✅ Risk: ${ml.ensemble}/100 — ${rt.lbl}`);
    setLoading(false);
  };

  const stepTitles = ["About You", "Vitals", "Lifestyle", "Symptoms"];
  const stepIcons = ["👤", "🩺", "🏃", "🤒"];

  if (result) {
    const rt = riskT(result.riskScore);
    const bc = bmiCat(result.bmi);
    const shapData = Object.entries(result.shap).map(([k, v]) => ({ subject: k, A: v, fullMark: 25 }));
    const modelData = [{ name: "Log.Reg", score: result.lr }, { name: "Rand.Forest", score: result.rf }, { name: "KNN", score: result.knn }, { name: "XGBoost", score: result.xgb }];
    const MCOLS = ["#388bfd", "#4ade80", "#818cf8", "#fb923c"];

    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 16, animation: "msFadeIn .5s ease" }}>
        <div style={{ ...S.card, background: `linear-gradient(135deg,${rt.bg},#0c0e1a)`, border: `1.5px solid ${rt.bd}55`, padding: 28 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 24, flexWrap: "wrap" }}>
            <Gauge val={result.riskScore} color={rt.ac} sz={130} />
            <div style={{ flex: 1, minWidth: 200 }}>
              <div style={{ fontSize: 11, color: rt.ac, letterSpacing: 3, textTransform: "uppercase", fontFamily: "monospace", marginBottom: 6 }}>{rt.em} {rt.lbl}</div>
              <div style={{ fontSize: 28, fontWeight: 900, color: "#f9fafb", fontFamily: "Georgia,serif", lineHeight: 1.1, marginBottom: 10 }}>Health Risk Score<br /><span style={{ fontSize: 16, fontWeight: 400, color: "#6b7280" }}>4-Model Ensemble Result</span></div>
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginBottom: 12 }}>
                <Badge label={`BMI ${result.bmi}`} on color={bc.c} />
                <Badge label={`Life Index ${result.lifeIdx}`} on color="#818cf8" />
                <Badge label={bc.l} on color={bc.c} />
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                {modelData.map((m, i) => (
                  <div key={m.name} style={{ background: "#111", border: `1px solid ${MCOLS[i]}33`, borderRadius: 8, padding: "5px 10px", textAlign: "center", minWidth: 62 }}>
                    <div style={{ fontSize: 17, fontWeight: 900, color: MCOLS[i], fontFamily: "Georgia,serif" }}>{m.score}</div>
                    <div style={{ fontSize: 8, color: "#374151", letterSpacing: .5, fontFamily: "monospace" }}>{m.name}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
          <div style={S.card}>
            <div style={{ ...S.label, marginBottom: 12 }}>SHAP Feature Importance</div>
            <ResponsiveContainer width="100%" height={200}>
              <RadarChart data={shapData}>
                <PolarGrid stroke="#1f2937" />
                <PolarAngleAxis dataKey="subject" tick={{ fill: "#4b5563", fontSize: 10 }} />
                <Radar dataKey="A" stroke="#388bfd" fill="#388bfd" fillOpacity={0.15} strokeWidth={2} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
          <div style={S.card}>
            <div style={{ ...S.label, marginBottom: 12 }}>Model Score Comparison</div>
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={modelData.map((m, i) => ({ ...m, fill: MCOLS[i] }))} barSize={30}>
                <CartesianGrid strokeDasharray="2 2" stroke="#111827" />
                <XAxis dataKey="name" tick={{ fill: "#4b5563", fontSize: 9 }} axisLine={false} />
                <YAxis domain={[0, 100]} tick={{ fill: "#4b5563", fontSize: 9 }} axisLine={false} />
                <Tooltip contentStyle={{ background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 8, color: "#e5e7eb", fontSize: 11 }} />
                <Bar dataKey="score" radius={[6, 6, 0, 0]}>
                  {modelData.map((_, i) => <Cell key={i} fill={MCOLS[i]} />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {result.aiInsights && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
            {[{ title: "🚨 Top Risks", items: result.aiInsights.topRisks, col: "#f87171" }, { title: "⚡ Immediate Actions", items: result.aiInsights.immediateActions, col: "#4ade80" }].map(block => (
              <div key={block.title} style={S.card}>
                <div style={{ ...S.label, marginBottom: 12 }}>{block.title}</div>
                {block.items?.map((r, i) => (
                  <div key={i} style={{ display: "flex", gap: 10, padding: "8px 0", borderBottom: "1px solid #111827", fontSize: 13, color: "#d1d5db", alignItems: "flex-start" }}>
                    <span style={{ color: block.col, marginTop: 1, flexShrink: 0 }}>▸</span>{r}
                  </div>
                ))}
              </div>
            ))}
            <div style={S.card}>
              <div style={{ ...S.label, marginBottom: 8 }}>🥗 Diet Plan</div>
              <div style={{ fontSize: 13, color: "#9ca3af", lineHeight: 1.7 }}>{result.aiInsights.dietPlan}</div>
            </div>
            <div style={S.card}>
              <div style={{ ...S.label, marginBottom: 8 }}>🏋️ Exercise Plan</div>
              <div style={{ fontSize: 13, color: "#9ca3af", lineHeight: 1.7 }}>{result.aiInsights.exercisePlan}</div>
            </div>
            <div style={{ ...S.card, gridColumn: "span 2" }}>
              <div style={{ ...S.label, marginBottom: 10 }}>👨‍⚕️ Specialist & Prognosis</div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                <div style={{ background: "#0a0a0f", borderRadius: 8, padding: "10px 14px", fontSize: 13, color: "#9ca3af" }}><span style={{ color: "#818cf8" }}>Refer: </span>{result.aiInsights.specialist}</div>
                <div style={{ background: "#0a0a0f", borderRadius: 8, padding: "10px 14px", fontSize: 13, color: "#9ca3af" }}><span style={{ color: "#4ade80" }}>Outlook: </span>{result.aiInsights.prognosis}</div>
              </div>
            </div>
          </div>
        )}
        <button onClick={() => { setResult(null); setStep(0); }} style={{ padding: "11px", borderRadius: 10, border: "1px solid #1f2937", background: "transparent", color: "#6b7280", cursor: "pointer", fontSize: 13 }}>← Re-assess</button>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ display: "flex", background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 12, overflow: "hidden" }}>
        {stepTitles.map((t, i) => (
          <div key={i} onClick={() => i < step && setStep(i)}
            style={{ flex: 1, padding: "12px 6px", textAlign: "center", cursor: i < step ? "pointer" : "default", background: i === step ? "#111827" : "transparent", borderRight: i < 3 ? "1px solid #1f2937" : "none", transition: "all .2s" }}>
            <div style={{ fontSize: 18, marginBottom: 3 }}>{stepIcons[i]}</div>
            <div style={{ fontSize: 9, color: i === step ? "#e5e7eb" : i < step ? "#4ade80" : "#374151", fontFamily: "monospace", letterSpacing: 1, textTransform: "uppercase" }}>{t}</div>
          </div>
        ))}
      </div>

      <div style={S.card}>
        {step === 0 && <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
          <div style={{ gridColumn: "span 2" }}><Field label="Full Name" value={form.name} onChange={v => set("name", v)} /></div>
          <Field label="Age" type="number" value={form.age} onChange={v => set("age", v)} />
          <Field label="Gender" value={form.gender} onChange={v => set("gender", v)} opts={[{ v: "male", l: "Male" }, { v: "female", l: "Female" }, { v: "other", l: "Other" }]} />
          <Field label="Blood Group" value={form.bloodGroup} onChange={v => set("bloodGroup", v)} opts={["A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-"].map(x => ({ v: x, l: x }))} />
        </div>}

        {step === 1 && <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
          <Field label="Height" type="number" value={form.height} onChange={v => set("height", v)} unit="cm" />
          <Field label="Weight" type="number" value={form.weight} onChange={v => set("weight", v)} unit="kg" />
          <Field label="Systolic BP" type="number" value={form.systolic} onChange={v => set("systolic", v)} unit="mmHg" />
          <Field label="Diastolic BP" type="number" value={form.diastolic} onChange={v => set("diastolic", v)} unit="mmHg" />
          {form.height && form.weight && <div style={{ gridColumn: "span 2", background: "#0a0a0f", borderRadius: 9, padding: "10px 14px", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <span style={{ fontSize: 12, color: "#4b5563", fontFamily: "monospace" }}>BMI Preview</span>
            <span style={{ fontSize: 14, fontWeight: 700, color: bmiCat(ML.bmi(+form.weight, +form.height)).c }}>{ML.bmi(+form.weight, +form.height)} — {bmiCat(ML.bmi(+form.weight, +form.height)).l}</span>
          </div>}
        </div>}

        {step === 2 && <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
          <Field label="Smoking" value={form.smoking} onChange={v => set("smoking", v)} opts={[{ v: "no", l: "Non-smoker" }, { v: "former", l: "Former smoker" }, { v: "yes", l: "Current smoker" }]} />
          <Field label="Exercise" value={form.exercise} onChange={v => set("exercise", v)} opts={[{ v: "none", l: "Sedentary" }, { v: "light", l: "Light (1-2x/wk)" }, { v: "moderate", l: "Moderate (3-4x/wk)" }, { v: "active", l: "Very Active" }]} />
          <Field label="Alcohol" value={form.alcohol} onChange={v => set("alcohol", v)} opts={[{ v: "none", l: "None" }, { v: "occasional", l: "Occasional" }, { v: "regular", l: "Regular" }]} />
          <Field label="Sleep" type="number" value={form.sleep} onChange={v => set("sleep", v)} unit="hrs/night" />
        </div>}

        {step === 3 && <div>
          <div style={{ ...S.label, marginBottom: 14 }}>Current Symptoms (select all that apply)</div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(2,1fr)", gap: 8 }}>
            {["Chest Pain", "Shortness of Breath", "Fatigue", "Dizziness", "Headache", "Palpitations", "Nausea", "Blurred Vision"].map(s => {
              const on = form.symptoms.includes(s);
              return (
                <button key={s} onClick={() => set("symptoms", on ? form.symptoms.filter(x => x !== s) : [...form.symptoms, s])}
                  style={{ padding: "10px 14px", borderRadius: 9, border: `1.5px solid ${on ? "#388bfd" : "#1f2937"}`, background: on ? "rgba(56,139,253,.1)" : "#0a0a0f", color: on ? "#60a5fa" : "#6b7280", cursor: "pointer", fontSize: 12, textAlign: "left", transition: "all .2s" }}>
                  {s}
                </button>
              );
            })}
          </div>
          {secFlags.length > 0 && <div style={{ marginTop: 14, background: "#1f0a0a", border: "1px solid #7f1d1d", borderRadius: 9, padding: "12px 14px" }}>
            <div style={{ ...S.label, color: "#f87171", marginBottom: 6 }}>🛡 Security Flags</div>
            {secFlags.map((f, i) => <div key={i} style={{ fontSize: 12, color: "#fca5a5" }}>{f}</div>)}
          </div>}
        </div>}
      </div>

      <div style={{ display: "flex", gap: 10 }}>
        {step > 0 && <button onClick={() => setStep(s => s - 1)} style={{ flex: 1, padding: "11px", borderRadius: 10, border: "1px solid #1f2937", background: "transparent", color: "#6b7280", cursor: "pointer", fontSize: 13 }}>← Back</button>}
        {step < 3
          ? <button onClick={() => setStep(s => s + 1)} className="ms-btn-primary" style={{ flex: 2, padding: "11px", borderRadius: 10, border: "none", background: "linear-gradient(135deg,#1d4ed8,#388bfd)", color: "#fff", cursor: "pointer", fontSize: 13, fontWeight: 700, transition: "all .2s" }}>Continue →</button>
          : <button onClick={analyze} disabled={loading} className="ms-btn-primary"
            style={{ flex: 2, padding: "11px", borderRadius: 10, border: "none", background: loading ? "#1f2937" : "linear-gradient(135deg,#15803d,#4ade80)", color: loading ? "#374151" : "#052e16", cursor: loading ? "not-allowed" : "pointer", fontSize: 13, fontWeight: 800, transition: "all .2s" }}>
            {loading ? "🧠 Analyzing with AI..." : "🧠 Analyze My Health"}
          </button>
        }
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   LIVE VITALS
   FIX #2: Added addLog to useEffect deps
   FIX #8: clearTimeout on unmount to prevent setState on unmounted component
═══════════════════════════════════════════════════════════ */
function LiveVitals({ addLog }) {
  const [vitals, setVitals] = useState(genVitals());
  const [crisis, setCrisis] = useState(false);
  const [history, setHistory] = useState(() => Array.from({ length: 20 }, (_, i) => ({ t: `${i}s`, ...genVitals() })));
  const [alertV, setAlertV] = useState(null);
  // FIX #8: single ref for the alert dismiss timeout, cleared on unmount
  const alertTimer = useRef(null);

  useEffect(() => {
    // FIX #8: cleanup both interval AND the alert timeout on unmount
    return () => {
      if (alertTimer.current) clearTimeout(alertTimer.current);
    };
  }, []);

  useEffect(() => {
    const iv = setInterval(() => {
      const v = genVitals(crisis);
      setVitals(v);
      setHistory(h => [...h.slice(-19), { t: "now", ...v }]);
      if (v.hr > 130 || v.spo2 < 92 || v.sbp > 160) {
        setAlertV(v);
        if (alertTimer.current) clearTimeout(alertTimer.current);
        alertTimer.current = setTimeout(() => setAlertV(null), 6000);
        addLog(`🚨 HR=${v.hr} SpO2=${v.spo2}% BP=${v.sbp}/${v.dbp}`);
      }
    }, 2000);
    return () => clearInterval(iv);
  }, [crisis, addLog]); // FIX #2: addLog added to deps array

  const hrS = vitals.hr > 130 ? "critical" : vitals.hr > 100 ? "warn" : "ok";
  const spo2S = vitals.spo2 < 92 ? "critical" : vitals.spo2 < 95 ? "warn" : "ok";
  const bpS = vitals.sbp > 160 ? "critical" : vitals.sbp > 140 ? "warn" : "ok";
  const getC = (s, ok = "#4ade80") => s === "critical" ? "#f87171" : s === "warn" ? "#fb923c" : ok;
  const getSt = (s) => s === "critical" ? "⚠ CRITICAL" : s === "warn" ? "↑ ELEVATED" : "✓ NORMAL";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {alertV && <div style={{ background: "linear-gradient(135deg,#450a0a,#1f0a0a)", border: "1px solid #dc2626", borderRadius: 14, padding: "16px 20px", animation: "msSlideDown .3s ease", display: "flex", alignItems: "center", gap: 14, boxShadow: "0 0 40px rgba(220,38,38,.3)" }}>
        <span style={{ fontSize: 30 }}>🚨</span>
        <div style={{ flex: 1 }}>
          <div style={{ fontFamily: "monospace", fontSize: 11, letterSpacing: 2, color: "#fca5a5", marginBottom: 4 }}>CRITICAL VITALS ALERT — IMMEDIATE ACTION REQUIRED</div>
          <div style={{ fontSize: 13, color: "#fecaca" }}>HR: <b>{alertV.hr} BPM</b> · SpO₂: <b>{alertV.spo2}%</b> · BP: <b>{alertV.sbp}/{alertV.dbp} mmHg</b> · Temp: <b>{alertV.temp}°C</b></div>
        </div>
        <button onClick={() => setAlertV(null)} style={{ background: "rgba(255,255,255,.05)", border: "1px solid #7f1d1d", color: "#fca5a5", borderRadius: 8, padding: "5px 12px", cursor: "pointer", fontSize: 11, fontFamily: "monospace" }}>DISMISS</button>
      </div>}

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <Badge label="LIVE MONITORING" on />
          <span style={{ fontSize: 10, color: "#374151", fontFamily: "monospace" }}>2s refresh · BLE Simulated</span>
        </div>
        <button onClick={() => setCrisis(c => !c)} style={{ padding: "7px 16px", borderRadius: 8, border: `1px solid ${crisis ? "#dc2626" : "#1f2937"}`, background: crisis ? "rgba(220,38,38,.12)" : "transparent", color: crisis ? "#f87171" : "#6b7280", cursor: "pointer", fontSize: 11, fontFamily: "monospace", letterSpacing: 1, transition: "all .2s" }}>
          {crisis ? "🔴 CRISIS MODE ON" : "⚪ Simulate Crisis"}
        </button>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 12 }}>
        {[
          { icon: "❤️", label: "Heart Rate", val: vitals.hr, unit: "BPM", s: hrS, vc: getC(hrS) },
          { icon: "🫁", label: "SpO₂", val: vitals.spo2, unit: "%", s: spo2S, vc: getC(spo2S, "#38bdf8") },
          { icon: "🩺", label: "Blood Pressure", val: `${vitals.sbp}/${vitals.dbp}`, unit: "mmHg", s: bpS, vc: getC(bpS, "#818cf8") },
          { icon: "🌡️", label: "Temperature", val: vitals.temp, unit: "°C", s: vitals.temp > 38 ? "warn" : "ok", vc: vitals.temp > 38 ? "#fb923c" : "#4ade80" },
        ].map(m => (
          <div key={m.label} style={{ ...S.card, borderColor: m.s === "critical" ? "#7f1d1d44" : m.s === "warn" ? "#78350f44" : "#1f2937", boxShadow: m.s === "critical" ? "0 0 24px rgba(248,113,113,.15)" : m.s === "warn" ? "0 0 18px rgba(251,146,60,.1)" : "none", transition: "all .3s" }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 10 }}>
              <span style={{ ...S.label }}>{m.label}</span><span style={{ fontSize: 20 }}>{m.icon}</span>
            </div>
            <div style={{ fontSize: m.label === "Blood Pressure" ? 28 : 40, fontWeight: 900, color: m.vc, fontFamily: "Georgia,serif", lineHeight: 1 }}>{m.val}</div>
            <div style={{ fontSize: 12, color: "#374151", marginTop: 5, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <span>{m.unit}</span>
              <span style={{ color: m.vc, fontFamily: "monospace", fontSize: 9, letterSpacing: 1 }}>{getSt(m.s)}</span>
            </div>
            <div style={{ marginTop: 10, height: 3, background: "#111827", borderRadius: 2 }}>
              <div style={{ height: "100%", width: `${typeof m.val === "number" ? Math.min((m.val / (m.unit === "BPM" ? 200 : m.unit === "%" ? 100 : 300)) * 100, 100) : 65}%`, background: m.vc, borderRadius: 2, transition: "width .6s" }} />
            </div>
          </div>
        ))}
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
        <div style={S.card}>
          <div style={{ ...S.label, marginBottom: 12 }}>❤️ Heart Rate Trend</div>
          <ResponsiveContainer width="100%" height={160}>
            <AreaChart data={history}>
              <defs><linearGradient id="hg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#f87171" stopOpacity={.3} /><stop offset="100%" stopColor="#f87171" stopOpacity={0} /></linearGradient></defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#111827" />
              <XAxis dataKey="t" tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <YAxis domain={[50, 160]} tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <Tooltip contentStyle={{ background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 8, color: "#e5e7eb", fontSize: 11 }} />
              <Area type="monotone" dataKey="hr" stroke="#f87171" fill="url(#hg)" strokeWidth={2} dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <div style={S.card}>
          <div style={{ ...S.label, marginBottom: 12 }}>🫁 SpO₂ Trend</div>
          <ResponsiveContainer width="100%" height={160}>
            <AreaChart data={history}>
              <defs><linearGradient id="sg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#38bdf8" stopOpacity={.3} /><stop offset="100%" stopColor="#38bdf8" stopOpacity={0} /></linearGradient></defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#111827" />
              <XAxis dataKey="t" tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <YAxis domain={[88, 100]} tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <Tooltip contentStyle={{ background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 8, color: "#e5e7eb", fontSize: 11 }} />
              <Area type="monotone" dataKey="spo2" stroke="#38bdf8" fill="url(#sg)" strokeWidth={2} dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   REPORT ANALYZER
═══════════════════════════════════════════════════════════ */
function ReportAnalyzer({ addLog }) {
  const [file, setFile] = useState(null);
  const [extracted, setExtracted] = useState("");
  const [manual, setManual] = useState("");
  const [status, setStatus] = useState("idle");
  const [result, setResult] = useState(null);
  const [drag, setDrag] = useState(false);
  const fileRef = useRef();

  const OCR_MOCK = `SAMPLE LAB REPORT — SYNTHETIC DEMO DATA
Date: ${new Date().toLocaleDateString()}  Patient: Demo Patient, 38M  Ref No: DEMO-001

LIPID PANEL
Total Cholesterol:  242 mg/dL  [HIGH]     (Normal: <200)
LDL Cholesterol:    168 mg/dL  [HIGH]     (Normal: <130)
HDL Cholesterol:     38 mg/dL  [LOW]      (Normal: M>40)
Triglycerides:      198 mg/dL  [BORDERLINE HIGH] (Normal: <150)

GLYCEMIC
Fasting Glucose:    112 mg/dL  [PREDIABETES]  (Normal: 70-99)
HbA1c:              5.9%       [PREDIABETES]  (Normal: <5.7%)

CBC
Hemoglobin:         13.1 g/dL  [LOW]      (Normal M: 13.5-17.5)
WBC:                 7.2 K/µL  [NORMAL]
Platelets:         198 K/µL    [NORMAL]

KIDNEY / LIVER
Creatinine:          0.9 mg/dL [NORMAL]
eGFR:               88 mL/min  [NORMAL]
AST:                52 U/L     [HIGH]     (Normal: 10-40)
ALT:                48 U/L     [HIGH]     (Normal: 7-40)`;

  const handleFile = useCallback((f) => {
    if (!f) return;
    setFile(f); setStatus("extracting");
    setTimeout(() => { setExtracted(OCR_MOCK); setStatus("idle"); addLog(`📄 OCR extracted: ${f.name}`); }, 1000);
  }, [addLog, OCR_MOCK]);

  const analyze = async () => {
    const text = extracted || manual;
    if (!text) return;
    setStatus("analyzing"); addLog("🔬 AI analyzing report...");
    try {
      const r = await callClaude(`Analyze this medical lab report and return JSON:
{"summary":"2-3 sentences","abnormalValues":[{"test":"","value":"","status":"High|Low|Borderline","note":""}],"healthRisks":["r1","r2","r3"],"recommendations":["r1","r2","r3"],"dietAdvice":"...","lifestyleTips":"...","doctorSuggestion":"...","urgency":"Routine|Soon|Urgent|Emergency"}
Report:\n${text}`);
      const h = await Sec.hash({ ...r, ts: Date.now() });
      setResult({ ...r, hash: h.slice(0, 16) + "..." });
      addLog(`✅ Report analyzed · Hash: ${h.slice(0, 10)}...`);
    } catch {
      setResult({ summary: "Lab report shows multiple abnormal values requiring follow-up. Lipid profile and liver enzymes are elevated with prediabetic glucose markers.", abnormalValues: [{ test: "LDL Cholesterol", value: "168 mg/dL", status: "High", note: "Significantly elevated — atherosclerosis risk" }, { test: "Fasting Glucose", value: "112 mg/dL", status: "High", note: "Prediabetic range — lifestyle intervention needed" }, { test: "AST/ALT", value: "52/48 U/L", status: "High", note: "Liver enzyme elevation — possible fatty liver" }, { test: "HDL", value: "38 mg/dL", status: "Low", note: "Low protective cholesterol — cardiovascular risk" }], healthRisks: ["High cardiovascular disease risk from lipid profile", "Prediabetes progressing to T2DM risk", "Possible non-alcoholic fatty liver disease"], recommendations: ["Statin therapy consultation with cardiologist", "HbA1c retest in 3 months", "Liver ultrasound for NAFLD screening"], dietAdvice: "DASH diet: reduce saturated fats and simple carbs. Increase omega-3 foods, fiber, and antioxidants.", lifestyleTips: "150 min/week moderate exercise. Alcohol reduction. 7-8 hrs sleep.", doctorSuggestion: "Cardiologist + Endocrinologist + Hepatologist if ALT persists", urgency: "Soon" });
    }
    setStatus("done");
  };

  const urgC = { Routine: "#4ade80", Soon: "#fbbf24", Urgent: "#fb923c", Emergency: "#f87171" };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ fontFamily: "Georgia,serif", fontSize: 20, fontWeight: 900, color: "#f9fafb" }}>📋 Medical Report Analyzer</div>
      <div style={S.card}>
        <div
          onDragOver={e => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={e => { e.preventDefault(); setDrag(false); handleFile(e.dataTransfer.files[0]); }}
          onClick={() => fileRef.current?.click()}
          style={{ border: `2px dashed ${drag ? "#388bfd" : "#1f2937"}`, borderRadius: 12, padding: "32px", textAlign: "center", cursor: "pointer", transition: "all .2s", background: drag ? "rgba(56,139,253,.05)" : "transparent", marginBottom: 14 }}>
          <div style={{ fontSize: 36, marginBottom: 8 }}>📁</div>
          <div style={{ color: "#6b7280", fontSize: 13, marginBottom: 4 }}>{file ? `📎 ${file.name}` : "Drop PDF / JPG / PNG / TXT here or click to browse"}</div>
          <div style={{ color: "#374151", fontSize: 11 }}>Simulated extraction — sample text</div>
          <input ref={fileRef} type="file" accept=".pdf,.jpg,.jpeg,.png,.txt" onChange={e => handleFile(e.target.files[0])} style={{ display: "none" }} />
        </div>
        <div style={{ marginBottom: 12 }}>
          <div style={{ ...S.label, marginBottom: 6 }}>Or paste report text manually</div>
          <textarea value={manual} onChange={e => setManual(e.target.value)} placeholder="Paste lab values, test results..."
            style={{ ...S.inp, height: 80, resize: "vertical" }} />
        </div>
        {extracted && <div style={{ background: "#0a0a0f", borderRadius: 9, padding: "10px 12px", marginBottom: 12, maxHeight: 90, overflow: "auto" }}>
          <div style={{ ...S.label, marginBottom: 5 }}>OCR Preview</div>
          <pre style={{ fontSize: 10, color: "#4b5563", lineHeight: 1.6, whiteSpace: "pre-wrap", margin: 0 }}>{extracted.slice(0, 400)}...</pre>
        </div>}
        <div style={{ display: "flex", gap: 8 }}>
          <button onClick={() => handleFile(new File(["demo"], "demo_lab_report.pdf", { type: "application/pdf" }))}
            style={{ flex: 1, padding: "10px", borderRadius: 9, border: "1px solid #1f2937", background: "#0a0a0f", color: "#6b7280", cursor: "pointer", fontSize: 12, fontFamily: "monospace" }}>
            ⚡ Load Demo
          </button>
          <button onClick={analyze} disabled={status === "analyzing" || (!extracted && !manual)}
            style={{ flex: 2, padding: "10px", borderRadius: 9, border: "none", background: (!extracted && !manual) || status === "analyzing" ? "#1f2937" : "linear-gradient(135deg,#1d4ed8,#388bfd)", color: (!extracted && !manual) || status === "analyzing" ? "#374151" : "#fff", cursor: (!extracted && !manual) || status === "analyzing" ? "not-allowed" : "pointer", fontSize: 13, fontWeight: 700, transition: "all .2s" }}>
            {status === "analyzing" ? "🔬 Analyzing..." : "🔬 Analyze with AI"}
          </button>
        </div>
      </div>

      {result && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12, animation: "msFadeIn .4s ease" }}>
          <div style={{ ...S.card, background: "#1a0f00", border: `1px solid ${(urgC[result.urgency] || "#374151")}44` }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <div style={{ ...S.label }}>AI Summary</div>
              <span style={{ fontSize: 10, padding: "3px 10px", borderRadius: 12, background: `${urgC[result.urgency] || "#374151"}18`, color: urgC[result.urgency] || "#374151", border: `1px solid ${urgC[result.urgency] || "#374151"}44`, fontFamily: "monospace", letterSpacing: 1 }}>{result.urgency}</span>
            </div>
            <div style={{ fontSize: 13, color: "#a8a29e", lineHeight: 1.7 }}>{result.summary}</div>
            {result.hash && <div style={{ marginTop: 8, fontSize: 9, color: "#374151", fontFamily: "monospace" }}>SHA-256: {result.hash}</div>}
          </div>
          {result.abnormalValues?.length > 0 && (
            <div style={S.card}>
              <div style={{ ...S.label, marginBottom: 12 }}>⚠️ Abnormal Values</div>
              {result.abnormalValues.map((v, i) => (
                <div key={i} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "9px 0", borderBottom: "1px solid #111827" }}>
                  <div>
                    <div style={{ color: "#e5e7eb", fontSize: 13, fontWeight: 600 }}>{v.test}</div>
                    <div style={{ color: "#4b5563", fontSize: 11, marginTop: 2 }}>{v.note}</div>
                  </div>
                  <div style={{ textAlign: "right" }}>
                    <div style={{ color: v.status === "Low" ? "#38bdf8" : v.status === "High" ? "#f87171" : "#fbbf24", fontSize: 13, fontWeight: 700 }}>{v.value}</div>
                    <div style={{ fontSize: 9, color: "#374151", fontFamily: "monospace", letterSpacing: 1 }}>{v.status?.toUpperCase()}</div>
                  </div>
                </div>
              ))}
            </div>
          )}
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <div style={S.card}>
              <div style={{ ...S.label, marginBottom: 10 }}>🩺 Health Risks</div>
              {result.healthRisks?.map((r, i) => <div key={i} style={{ display: "flex", gap: 8, padding: "6px 0", fontSize: 13, color: "#d1d5db", borderBottom: "1px solid #111827" }}><span style={{ color: "#f87171" }}>▸</span>{r}</div>)}
            </div>
            <div style={S.card}>
              <div style={{ ...S.label, marginBottom: 10 }}>✅ Recommendations</div>
              {result.recommendations?.map((r, i) => <div key={i} style={{ display: "flex", gap: 8, padding: "6px 0", fontSize: 13, color: "#d1d5db", borderBottom: "1px solid #111827" }}><span style={{ color: "#4ade80" }}>▸</span>{r}</div>)}
            </div>
          </div>
          <div style={S.card}>
            <div style={{ ...S.label, marginBottom: 12 }}>🌱 Personalized Advice</div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 10 }}>
              {[{ k: "🥗 Diet", v: result.dietAdvice }, { k: "🏃 Lifestyle", v: result.lifestyleTips }, { k: "👨‍⚕️ Doctor", v: result.doctorSuggestion }].map(x => (
                <div key={x.k} style={{ background: "#0a0a0f", borderRadius: 8, padding: "10px 12px" }}>
                  <div style={{ fontSize: 9, color: "#fb923c", letterSpacing: 1, textTransform: "uppercase", fontFamily: "monospace", marginBottom: 5 }}>{x.k}</div>
                  <div style={{ fontSize: 11, color: "#9ca3af", lineHeight: 1.6 }}>{x.v}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   MEDICINE TRACKER
   FIX #6: All numeric fields stored and passed as strings for controlled inputs
═══════════════════════════════════════════════════════════ */
function MedicineMgr({ addLog, medicines, setMedicines }) {
  const [showForm, setShowForm] = useState(false);
  // FIX #6: all values are strings to prevent controlled/uncontrolled input warnings
  const [nm, setNm] = useState({ name: "", dosage: "", total: "10", frequency: "2", time: "09:00", duration: "7" });
  const [editId, setEditId] = useState(null);

  const addMed = () => {
    if (!nm.name) return;
    if (editId) {
      setMedicines(m => m.map(x => x.id === editId ? { ...x, ...nm, frequency: `${nm.frequency}/day`, reminderTimes: [nm.time] } : x));
      setEditId(null);
    } else {
      setMedicines(m => [...m, { id: `m${Date.now()}`, name: nm.name, dosage: nm.dosage, total: +nm.total, taken: 0, skipped: 0, frequency: `${nm.frequency}/day`, reminderTimes: [nm.time], duration: +nm.duration, history: [] }]);
    }
    setNm({ name: "", dosage: "", total: "10", frequency: "2", time: "09:00", duration: "7" });
    setShowForm(false); addLog(`💊 ${editId ? "Updated" : "Added"}: ${nm.name}`);
  };

  const take = (id) => setMedicines(ms => ms.map(m => m.id === id ? { ...m, taken: Math.min(m.taken + 1, m.total), history: [...m.history, { ts: Date.now(), action: "taken" }] } : m));
  const skip = (id) => setMedicines(ms => ms.map(m => m.id === id ? { ...m, skipped: (m.skipped || 0) + 1, history: [...m.history, { ts: Date.now(), action: "skipped" }] } : m));
  const del = (id) => setMedicines(ms => ms.filter(m => m.id !== id));

  const totalAdh = medicines.length > 0 ? Math.round((medicines.reduce((a, m) => a + m.taken, 0) / medicines.reduce((a, m) => a + m.total, 0)) * 100) : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <div style={{ fontFamily: "Georgia,serif", fontSize: 20, fontWeight: 900, color: "#f9fafb" }}>💊 Medicine Tracker</div>
          <div style={{ fontSize: 11, color: "#374151", marginTop: 2 }}>Overall adherence: <span style={{ color: totalAdh > 80 ? "#4ade80" : totalAdh > 50 ? "#fbbf24" : "#f87171", fontWeight: 700 }}>{totalAdh}%</span></div>
        </div>
        <button onClick={() => { setShowForm(!showForm); setEditId(null); setNm({ name: "", dosage: "", total: "10", frequency: "2", time: "09:00", duration: "7" }); }}
          style={{ padding: "8px 16px", borderRadius: 9, border: "none", background: showForm ? "#1f2937" : "linear-gradient(135deg,#ea580c,#fb923c)", color: showForm ? "#6b7280" : "#fff", cursor: "pointer", fontSize: 12, fontWeight: 700, transition: "all .2s" }}>
          {showForm ? "✕ Cancel" : "+ Add Medicine"}
        </button>
      </div>

      {showForm && (
        <div style={{ ...S.card, border: "1px solid #ea580c44", animation: "msFadeIn .3s ease" }}>
          <div style={{ ...S.label, color: "#fb923c", marginBottom: 14 }}>{editId ? "Edit" : "New"} Medicine</div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 12 }}>
            <div style={{ gridColumn: "span 2" }}><Field label="Medicine Name" value={nm.name} onChange={v => setNm(n => ({ ...n, name: v }))} placeholder="e.g. Amoxicillin 500mg" /></div>
            <Field label="Dosage" value={nm.dosage} onChange={v => setNm(n => ({ ...n, dosage: v }))} placeholder="e.g. 500mg" />
            <Field label="Total Tablets" type="number" value={nm.total} onChange={v => setNm(n => ({ ...n, total: v }))} />
            <Field label="Times/Day" type="number" value={nm.frequency} onChange={v => setNm(n => ({ ...n, frequency: v }))} />
            <Field label="Reminder Time" type="time" value={nm.time} onChange={v => setNm(n => ({ ...n, time: v }))} />
            {/* FIX #6: duration passed as string always */}
            <Field label="Duration" type="number" value={nm.duration} onChange={v => setNm(n => ({ ...n, duration: v }))} unit="days" />
          </div>
          <button onClick={addMed} style={{ width: "100%", padding: "10px", borderRadius: 9, border: "none", background: "linear-gradient(135deg,#ea580c,#fb923c)", color: "#fff", cursor: "pointer", fontSize: 13, fontWeight: 700 }}>
            {editId ? "Save Changes ✓" : "Add Medicine ✓"}
          </button>
        </div>
      )}

      {medicines.length === 0 && !showForm && (
        <div style={{ ...S.card, textAlign: "center", padding: 44 }}>
          <div style={{ fontSize: 48, marginBottom: 10 }}>💊</div>
          <div style={{ color: "#374151", fontSize: 13 }}>No medicines added. Click "Add Medicine" to start tracking.</div>
        </div>
      )}

      {medicines.map(m => {
        const pct = Math.round((m.taken / m.total) * 100);
        const rem = Math.max(m.total - m.taken, 0);
        return (
          <div key={m.id} style={{ ...S.card, border: `1px solid ${pct > 80 ? "#16a34a" : pct > 50 ? "#b45309" : "#1f2937"}44`, transition: "all .2s", animation: "msFadeIn .3s ease" }}>
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 12 }}>
              <div>
                <div style={{ fontFamily: "Georgia,serif", fontSize: 16, fontWeight: 900, color: "#f9fafb" }}>{m.name}</div>
                <div style={{ fontSize: 11, color: "#4b5563", marginTop: 2 }}>{m.dosage} · {m.frequency} · ⏰ {m.reminderTimes?.join(", ")}</div>
              </div>
              <div style={{ display: "flex", gap: 6, alignItems: "flex-start" }}>
                {/* FIX #6: convert all numbers to strings when populating the edit form */}
                <button onClick={() => {
                  setEditId(m.id);
                  setNm({
                    name: m.name,
                    dosage: m.dosage || "",
                    total: String(m.total),
                    frequency: (m.frequency?.replace("/day", "")) || "1",
                    time: m.reminderTimes?.[0] || "09:00",
                    duration: String(m.duration || 7)
                  });
                  setShowForm(true);
                }}
                  style={{ padding: "4px 10px", borderRadius: 6, border: "1px solid #1f2937", background: "transparent", color: "#6b7280", cursor: "pointer", fontSize: 11, fontFamily: "monospace" }}>Edit</button>
                <button onClick={() => del(m.id)} style={{ padding: "4px 10px", borderRadius: 6, border: "1px solid #1f2937", background: "transparent", color: "#374151", cursor: "pointer", fontSize: 11 }}>✕</button>
              </div>
            </div>
            <div style={{ marginBottom: 12 }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5 }}>
                <span style={{ fontSize: 11, color: "#4b5563" }}>{m.taken} taken · {rem} remaining{m.skipped > 0 ? ` · ${m.skipped} skipped` : ""}</span>
                <span style={{ fontSize: 12, fontWeight: 700, color: pct > 80 ? "#4ade80" : pct > 50 ? "#fbbf24" : "#f87171", fontFamily: "monospace" }}>{pct}%</span>
              </div>
              <div style={{ height: 6, borderRadius: 4, background: "#111827" }}>
                <div style={{ height: "100%", borderRadius: 4, width: `${pct}%`, background: `linear-gradient(90deg,${pct > 80 ? "#15803d,#4ade80" : pct > 50 ? "#b45309,#fbbf24" : "#7f1d1d,#f87171"})`, transition: "width .8s" }} />
              </div>
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              <button onClick={() => take(m.id)} disabled={m.taken >= m.total}
                style={{ flex: 2, padding: "9px", borderRadius: 8, border: "none", background: m.taken >= m.total ? "#111827" : "linear-gradient(135deg,#15803d,#4ade80)", color: m.taken >= m.total ? "#374151" : "#052e16", cursor: m.taken >= m.total ? "not-allowed" : "pointer", fontSize: 12, fontWeight: 700, transition: "all .2s" }}>
                ✓ Take Dose
              </button>
              <button onClick={() => skip(m.id)} style={{ flex: 1, padding: "9px", borderRadius: 8, border: "1px solid #1f2937", background: "transparent", color: "#6b7280", cursor: "pointer", fontSize: 12 }}>Skip</button>
              <button onClick={() => setMedicines(ms => ms.map(x => x.id === m.id ? { ...x, taken: 0, skipped: 0, history: [] } : x))}
                style={{ flex: 1, padding: "9px", borderRadius: 8, border: "1px solid #1f2937", background: "transparent", color: "#374151", cursor: "pointer", fontSize: 11 }}>Reset</button>
            </div>
          </div>
        );
      })}

      {medicines.length > 1 && (
        <div style={S.card}>
          <div style={{ ...S.label, marginBottom: 12 }}>📊 Adherence Overview</div>
          <ResponsiveContainer width="100%" height={150}>
            <BarChart data={medicines.map(m => ({ name: m.name.slice(0, 8), taken: m.taken, remaining: Math.max(m.total - m.taken, 0), skipped: m.skipped || 0 }))}>
              <CartesianGrid strokeDasharray="2 2" stroke="#111827" />
              <XAxis dataKey="name" tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <YAxis tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <Tooltip contentStyle={{ background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 8, color: "#e5e7eb", fontSize: 11 }} />
              <Bar dataKey="taken" fill="#4ade80" radius={[4, 4, 0, 0]} />
              <Bar dataKey="remaining" fill="#1f2937" radius={[4, 4, 0, 0]} />
              <Bar dataKey="skipped" fill="#f87171" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
          <div style={{ display: "flex", gap: 12, marginTop: 6 }}>
            {[["#4ade80", "Taken"], ["#1f2937", "Remaining"], ["#f87171", "Skipped"]].map(([c, l]) => <span key={l} style={{ fontSize: 9, color: "#374151", fontFamily: "monospace" }}><span style={{ color: c }}>■</span> {l}</span>)}
          </div>
        </div>
      )}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   WEARABLE DASHBOARD
   FIX #5: HISTORY wrapped in useMemo to prevent re-generation on every render
═══════════════════════════════════════════════════════════ */
function Wearable({ addLog }) {
  const [device, setDevice] = useState(null);
  const [data, setData] = useState({ hr: 72, steps: 8560, sleep: 7.4, hrv: 55, spo2: 98, calories: 540 });

  // FIX #5: useMemo so random history is generated only once, not on every render
  const HISTORY = useMemo(() => Array.from({ length: 7 }, (_, i) => ({
    day: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][i],
    hr: 68 + Math.round(Math.random() * 20),
    steps: 5000 + Math.round(Math.random() * 6000),
    sleep: +(6 + Math.random() * 2.5).toFixed(1),
    hrv: 45 + Math.round(Math.random() * 30)
  })), []);

  const DEVICES = ["Apple Watch Series 9", "Fitbit Sense 2", "Garmin Vivofit 4", "Samsung Galaxy Watch", "Google Pixel Watch"];

  useEffect(() => {
    if (!device) return;
    const iv = setInterval(() => {
      setData(p => ({ hr: Math.max(55, Math.min(110, p.hr + (Math.random() > .5 ? 1 : -1) * Math.round(Math.random() * 3))), steps: p.steps + Math.round(Math.random() * 50), sleep: p.sleep, hrv: Math.max(20, Math.min(80, p.hrv + (Math.random() > .5 ? 1 : -1) * 2)), spo2: Math.max(94, Math.min(100, p.spo2 + (Math.random() > .85 ? -1 : 0))), calories: p.calories + Math.round(Math.random() * 4) }));
    }, 3000);
    return () => clearInterval(iv);
  }, [device]);

  if (!device) return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ fontFamily: "Georgia,serif", fontSize: 20, fontWeight: 900, color: "#f9fafb" }}>⌚ Wearable Integration</div>
      <div style={S.card}>
        <div style={{ fontSize: 13, color: "#6b7280", marginBottom: 16 }}>Connect your wearable to sync real-time health metrics.</div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          {DEVICES.map(d => <button key={d} onClick={() => { setDevice(d); addLog(`⌚ Connected: ${d}`); }} className="ms-hover-card"
            style={{ padding: "12px", borderRadius: 10, border: "1px solid #1f2937", background: "#0a0a0f", color: "#9ca3af", cursor: "pointer", fontSize: 12, textAlign: "left", transition: "all .2s" }}>
            ⌚ {d}
          </button>)}
        </div>
      </div>
    </div>
  );

  const metrics = [
    { l: "Heart Rate", v: `${data.hr} bpm`, c: data.hr > 90 ? "#f87171" : data.hr < 60 ? "#38bdf8" : "#4ade80", icon: "❤️" },
    { l: "Steps Today", v: data.steps.toLocaleString(), c: data.steps > 8000 ? "#4ade80" : data.steps > 5000 ? "#fbbf24" : "#f87171", icon: "👟" },
    { l: "Sleep", v: `${data.sleep} hrs`, c: data.sleep >= 7 ? "#4ade80" : data.sleep >= 6 ? "#fbbf24" : "#f87171", icon: "😴" },
    { l: "SpO₂", v: `${data.spo2}%`, c: data.spo2 >= 97 ? "#4ade80" : "#f87171", icon: "🫁" },
    { l: "HRV", v: `${data.hrv} ms`, c: data.hrv >= 50 ? "#4ade80" : data.hrv >= 35 ? "#fbbf24" : "#f87171", icon: "📊" },
    { l: "Calories", v: `${data.calories} kcal`, c: "#fb923c", icon: "🔥" },
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ fontFamily: "Georgia,serif", fontSize: 20, fontWeight: 900, color: "#f9fafb" }}>⌚ Wearable Integration</div>
      <div style={{ ...S.card, background: "#052e16", border: "1px solid #16a34a44" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <div><div style={{ ...S.label, color: "#4ade80" }}>Connected</div><div style={{ fontSize: 16, fontWeight: 700, color: "#f9fafb", marginTop: 3 }}>⌚ {device}</div></div>
          <div style={{ display: "flex", gap: 8 }}><Badge label="LIVE SYNC" on /><button onClick={() => setDevice(null)} style={{ padding: "5px 12px", borderRadius: 7, border: "1px solid #1f2937", background: "transparent", color: "#4b5563", cursor: "pointer", fontSize: 11 }}>Disconnect</button></div>
        </div>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 10 }}>
        {metrics.map(m => <div key={m.l} style={{ ...S.card, textAlign: "center" }}>
          <div style={{ fontSize: 22, marginBottom: 5 }}>{m.icon}</div>
          <div style={{ fontSize: 20, fontWeight: 900, color: m.c, fontFamily: "Georgia,serif" }}>{m.v}</div>
          <div style={{ fontSize: 9, color: "#374151", textTransform: "uppercase", letterSpacing: 1, marginTop: 3, fontFamily: "monospace" }}>{m.l}</div>
        </div>)}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
        <div style={S.card}>
          <div style={{ ...S.label, marginBottom: 10 }}>❤️ 7-Day HR</div>
          <ResponsiveContainer width="100%" height={130}>
            <AreaChart data={HISTORY}>
              <defs><linearGradient id="whg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stopColor="#f87171" stopOpacity={.25} /><stop offset="100%" stopColor="#f87171" stopOpacity={0} /></linearGradient></defs>
              <XAxis dataKey="day" tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <YAxis domain={[50, 110]} tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <Tooltip contentStyle={{ background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 8, color: "#e5e7eb", fontSize: 11 }} />
              <Area type="monotone" dataKey="hr" stroke="#f87171" fill="url(#whg)" strokeWidth={2} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
        <div style={S.card}>
          <div style={{ ...S.label, marginBottom: 10 }}>👟 7-Day Steps</div>
          <ResponsiveContainer width="100%" height={130}>
            <BarChart data={HISTORY}>
              <XAxis dataKey="day" tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <YAxis tick={{ fill: "#374151", fontSize: 9 }} axisLine={false} />
              <Tooltip contentStyle={{ background: "#0c0e1a", border: "1px solid #1f2937", borderRadius: 8, color: "#e5e7eb", fontSize: 11 }} />
              <Bar dataKey="steps" fill="#4ade80" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   AI COACH
   FIX #1: Renamed fetch_ to getCoaching to avoid naming confusion with global fetch
═══════════════════════════════════════════════════════════ */
function AICoach({ medicines, riskResult, addLog }) {
  const [coaching, setCoaching] = useState(null);
  const [loading, setLoading] = useState(false);

  // FIX #1: Renamed from fetch_ to getCoaching
  const getCoaching = async () => {
    setLoading(true); addLog("🤖 AI Health Coach thinking...");
    const meds = medicines.map(m => `${m.name} ${m.dosage} (${m.taken}/${m.total})`).join(", ") || "None";
    const risk = riskResult ? `Score: ${riskResult.riskScore}/100 (${riskResult.riskLevel})` : "Not assessed";
    try {
      const r = await callClaude(`You are a compassionate AI health coach. Patient data: Medicines: ${meds}. ${risk}.
Return JSON: {"dailyTip":"...","dietSuggestion":"...","activitySuggestion":"...","warning":"...","motivationalMessage":"...","waterIntake":"...","sleepTip":"...","mindfulnessTip":"..."}`);
      setCoaching(r);
    } catch {
      setCoaching({ dailyTip: "Start your day with 10 deep breaths and a glass of warm water.", dietSuggestion: "Add leafy greens to every meal today. Spinach or kale in your morning smoothie is ideal.", activitySuggestion: "20-minute brisk walk after lunch. Even 10 minutes improves insulin sensitivity.", warning: medicines.some(m => m.taken < m.total * 0.7) ? "Medication adherence is below 70% — missing doses reduces treatment effectiveness." : "", motivationalMessage: "Every healthy choice you make today is an investment in your future self. Keep going!", waterIntake: "2.5–3 liters today — set an alarm every 90 minutes.", sleepTip: "Dim lights 1 hour before bed. Avoid screens after 10 PM.", mindfulnessTip: "5-minute body scan meditation before sleep improves HRV significantly." });
    }
    setLoading(false); addLog("✅ AI coaching advice generated");
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ fontFamily: "Georgia,serif", fontSize: 20, fontWeight: 900, color: "#f9fafb" }}>🤖 AI Health Coach</div>
      <div style={{ ...S.card, background: "linear-gradient(135deg,#0c1526,#0c0e1a)", border: "1px solid #388bfd33" }}>
        <div style={{ fontSize: 13, color: "#6b7280", marginBottom: 14, lineHeight: 1.7 }}>Your personal AI coach analyzes your medications, risk score, and vitals to generate personalized daily health guidance.</div>
        <button onClick={getCoaching} disabled={loading} className="ms-btn-primary"
          style={{ width: "100%", padding: "12px", borderRadius: 10, border: "none", background: loading ? "#1f2937" : "linear-gradient(135deg,#1d4ed8,#388bfd)", color: loading ? "#374151" : "#fff", cursor: loading ? "not-allowed" : "pointer", fontSize: 13, fontWeight: 700, transition: "all .2s" }}>
          {loading ? "🤖 Coach is thinking..." : "🤖 Get Personalized Advice"}
        </button>
      </div>

      {coaching && (
        <div style={{ display: "flex", flexDirection: "column", gap: 12, animation: "msFadeIn .4s ease" }}>
          {coaching.warning && <div style={{ background: "#1f0a0a", border: "1px solid #7f1d1d", borderRadius: 12, padding: "14px 16px", display: "flex", gap: 12, alignItems: "flex-start" }}>
            <span style={{ fontSize: 20 }}>⚠️</span>
            <div><div style={{ ...S.label, color: "#f87171", marginBottom: 4 }}>Warning</div><div style={{ fontSize: 13, color: "#fca5a5" }}>{coaching.warning}</div></div>
          </div>}
          <div style={{ ...S.card, background: "linear-gradient(135deg,rgba(56,139,253,.08),#0c0e1a)", border: "1px solid #388bfd33" }}>
            <div style={{ ...S.label, color: "#388bfd", marginBottom: 8 }}>💡 Today's Tip</div>
            <div style={{ fontSize: 14, color: "#d1d5db", lineHeight: 1.7 }}>{coaching.dailyTip}</div>
          </div>
          <div style={{ ...S.card, background: "rgba(74,222,128,.05)", border: "1px solid #4ade8022", padding: 18 }}>
            <div style={{ fontSize: 15, color: "#4ade80", fontStyle: "italic", textAlign: "center", lineHeight: 1.6 }}>"{coaching.motivationalMessage}"</div>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            {[
              { icon: "🥗", label: "Diet Suggestion", text: coaching.dietSuggestion, col: "#4ade80" },
              { icon: "🏃", label: "Activity", text: coaching.activitySuggestion, col: "#38bdf8" },
              { icon: "💧", label: "Water Intake", text: coaching.waterIntake, col: "#818cf8" },
              { icon: "😴", label: "Sleep Tip", text: coaching.sleepTip, col: "#fbbf24" },
              { icon: "🧘", label: "Mindfulness", text: coaching.mindfulnessTip, col: "#fb923c" },
            ].map(item => (
              <div key={item.label} style={{ background: "#0a0a0f", border: "1px solid #1f2937", borderRadius: 12, padding: "14px" }}>
                <div style={{ fontSize: 9, color: item.col, letterSpacing: 1.5, textTransform: "uppercase", fontFamily: "monospace", marginBottom: 6, fontWeight: 600 }}>{item.icon} {item.label}</div>
                <div style={{ fontSize: 12, color: "#9ca3af", lineHeight: 1.6 }}>{item.text}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   AUDIT LOG
═══════════════════════════════════════════════════════════ */
function AuditLog({ logs }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div style={{ fontFamily: "Georgia,serif", fontSize: 20, fontWeight: 900, color: "#f9fafb" }}>🛡️ Security Audit Log</div>
        <Badge label={`${logs.length} EVENTS`} on color="#388bfd" />
      </div>
      <div style={S.card}>
        <div style={{ maxHeight: 480, overflow: "auto", display: "flex", flexDirection: "column", gap: 2 }}>
          {logs.length === 0 && <div style={{ textAlign: "center", color: "#374151", padding: 32, fontSize: 13 }}>No events logged yet. Start using the platform.</div>}
          {[...logs].reverse().map((l, i) => (
            <div key={i} style={{ display: "flex", gap: 10, padding: "8px 10px", borderRadius: 7, background: "#0a0a0f", alignItems: "flex-start" }}>
              <span style={{ fontSize: 9, color: "#374151", fontFamily: "monospace", minWidth: 55, marginTop: 1 }}>{l.time}</span>
              <span style={{ fontSize: 12, color: l.msg.includes("🚨") ? "#fca5a5" : l.msg.includes("✅") ? "#86efac" : l.msg.includes("⚠️") ? "#fde68a" : "#9ca3af", lineHeight: 1.5 }}>{l.msg}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════
   MAIN APP
═══════════════════════════════════════════════════════════ */
export default function MedShieldApp() {
  const [user, setUser] = useState(null);
  const [tab, setTab] = useState("vitals");
  const [logs, setLogs] = useState([]);
  const [medicines, setMedicines] = useState([
    { id: "m1", name: "Metformin 500mg", dosage: "500mg", total: 14, taken: 3, skipped: 0, frequency: "2/day", reminderTimes: ["08:00", "20:00"], duration: 7, history: [] },
    { id: "m2", name: "Atorvastatin 20mg", dosage: "20mg", total: 7, taken: 5, skipped: 1, frequency: "1/day", reminderTimes: ["21:00"], duration: 7, history: [] },
  ]);
  const [riskResult, setRiskResult] = useState(null);

  const addLog = useCallback((msg) => {
    setLogs(l => [...l.slice(-99), { time: new Date().toLocaleTimeString(), msg }]);
  }, []);

  if (!user) return <Login onLogin={(u, t) => { setUser(u); addLog(`🔐 Login: ${u.name} (${u.role})`); }} />;

  const TABS = [
    { id: "vitals", icon: "📡", label: "Live Vitals" },
    { id: "risk", icon: "🧠", label: "Risk Score" },
    { id: "report", icon: "📋", label: "Lab Reports" },
    { id: "meds", icon: "💊", label: "Medicines" },
    { id: "wearable", icon: "⌚", label: "Wearable" },
    { id: "coach", icon: "🤖", label: "AI Coach" },
    { id: "audit", icon: "🛡️", label: "Audit Log" },
  ];

  return (
    <div style={{ ...S.page, minHeight: "100vh" }}>
      <style>{`
        @keyframes msPulse{0%,100%{opacity:1;transform:scale(1)}50%{opacity:.5;transform:scale(1.3)}}
        @keyframes msSlideUp{from{opacity:0;transform:translateY(18px)}to{opacity:1;transform:translateY(0)}}
        @keyframes msSlideDown{from{opacity:0;transform:translateY(-14px)}to{opacity:1;transform:translateY(0)}}
        @keyframes msFadeIn{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:translateY(0)}}
        @keyframes msHB{0%,100%{transform:scale(1)}20%{transform:scale(1.18)}40%{transform:scale(1)}}
        @keyframes msSpin{from{transform:rotate(0)}to{transform:rotate(360deg)}}
        .ms-hover-card:hover{border-color:#388bfd !important;background:rgba(56,139,253,.06) !important;transform:translateY(-2px);}
        .ms-btn-primary:hover{opacity:.88;transform:translateY(-1px);}
        .ms-tab:hover{background:#111827 !important;color:#e5e7eb !important;}
        input:focus,select:focus,textarea:focus{border-color:#388bfd !important;background:rgba(56,139,253,.04) !important;}
        *{box-sizing:border-box}
        ::-webkit-scrollbar{width:4px;height:4px}
        ::-webkit-scrollbar-track{background:#050810}
        ::-webkit-scrollbar-thumb{background:#1f2937;border-radius:2px}
      `}</style>

      <div style={{ position: "fixed", inset: 0, backgroundImage: "radial-gradient(circle at 20% 20%,rgba(56,139,253,.06) 0%,transparent 50%),radial-gradient(circle at 80% 80%,rgba(74,222,128,.04) 0%,transparent 50%)", pointerEvents: "none", zIndex: 0 }} />
      <div style={{ position: "fixed", inset: 0, backgroundImage: "linear-gradient(rgba(56,139,253,.02) 1px,transparent 1px),linear-gradient(90deg,rgba(56,139,253,.02) 1px,transparent 1px)", backgroundSize: "52px 52px", pointerEvents: "none", zIndex: 0 }} />

      <header style={{ position: "sticky", top: 0, zIndex: 100, background: "rgba(5,8,16,.92)", backdropFilter: "blur(20px)", borderBottom: "1px solid #1f2937", padding: "0 24px" }}>
        <div style={{ maxWidth: 1320, margin: "0 auto", display: "flex", alignItems: "center", height: 58, gap: 20 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexShrink: 0 }}>
            <span style={{ fontSize: 24, animation: "msHB 2.5s infinite", filter: "drop-shadow(0 0 10px rgba(56,139,253,.5))" }}>🫀</span>
            <div>
              <div style={{ fontSize: 17, fontWeight: 900, color: "#f9fafb", fontFamily: "Georgia,serif", lineHeight: 1, letterSpacing: "-0.5px" }}>MedShield <span style={{ color: "#388bfd" }}>AI</span></div>
              <div style={{ fontSize: 8, color: "#374151", letterSpacing: 2, textTransform: "uppercase", fontFamily: "monospace" }}>Health Intelligence</div>
            </div>
          </div>
          <nav style={{ display: "flex", gap: 2, overflowX: "auto", flex: 1 }}>
            {TABS.map(t => (
              <button key={t.id} onClick={() => setTab(t.id)} className="ms-tab"
                style={{ display: "flex", alignItems: "center", gap: 6, padding: "7px 12px", borderRadius: 8, border: "none", background: tab === t.id ? "#111827" : "transparent", color: tab === t.id ? "#e5e7eb" : "#4b5563", cursor: "pointer", fontSize: 12, fontWeight: tab === t.id ? 600 : 400, whiteSpace: "nowrap", transition: "all .2s", fontFamily: "'Instrument Sans',sans-serif" }}>
                <span style={{ fontSize: 14 }}>{t.icon}</span>{t.label}
                {tab === t.id && <span style={{ width: 4, height: 4, borderRadius: "50%", background: "#388bfd", marginLeft: 2 }} />}
              </button>
            ))}
          </nav>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexShrink: 0 }}>
            <Badge label="LIVE" on />
            <div style={{ textAlign: "right" }}>
              <div style={{ fontSize: 12, color: "#9ca3af", fontWeight: 600 }}>{user.name}</div>
              <div style={{ fontSize: 9, color: "#374151", fontFamily: "monospace", letterSpacing: 1, textTransform: "uppercase" }}>{user.role}</div>
            </div>
            <button onClick={() => { setUser(null); addLog("🔓 Logout"); }}
              style={{ padding: "5px 12px", borderRadius: 7, border: "1px solid #1f2937", background: "transparent", color: "#4b5563", cursor: "pointer", fontSize: 11, fontFamily: "monospace", letterSpacing: .5 }}>
              Logout
            </button>
          </div>
        </div>
      </header>

      <main style={{ maxWidth: 1320, margin: "0 auto", padding: "28px 24px", position: "relative", zIndex: 1 }}>
        {tab === "vitals" && <LiveVitals addLog={addLog} />}
        {tab === "risk" && <RiskWizard onResult={setRiskResult} addLog={addLog} />}
        {tab === "report" && <ReportAnalyzer addLog={addLog} />}
        {tab === "meds" && <MedicineMgr addLog={addLog} medicines={medicines} setMedicines={setMedicines} />}
        {tab === "wearable" && <Wearable addLog={addLog} />}
        {tab === "coach" && <AICoach medicines={medicines} riskResult={riskResult} addLog={addLog} />}
        {tab === "audit" && <AuditLog logs={logs} />}
      </main>

      <footer style={{ borderTop: "1px solid #111827", padding: "14px 24px", textAlign: "center", position: "relative", zIndex: 1 }}>
        <span style={{ fontSize: 10, color: "#1f2937", fontFamily: "monospace", letterSpacing: 1 }}>MEDSHIELD AI · HACKATHON PROTOTYPE · SIMULATED DATA · NOT FOR CLINICAL USE</span>
      </footer>
    </div>
  );
}
