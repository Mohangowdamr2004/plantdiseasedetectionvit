import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client.js";
import Botanical from "../components/Botanical.jsx";
import Icon from "../components/Icon.jsx";

const slug = (s) => String(s || "").toLowerCase().replace(/[^a-z]+/g, "");

const TIERS = [
  ["Confirmed", "ok", "Both models agree and the safety checks pass."],
  ["Probable", "info", "A likely answer — shown as a lead, not a diagnosis."],
  ["Uncertain", "warn", "Plantify says it cannot tell, instead of guessing."],
  ["Possibly unsupported", "warn", "The photo looks unlike anything Plantify was trained on."],
  ["Unsuitable image", "err", "Too blurry, dark or not a plant: no diagnosis is attempted."],
];

export default function Landing() {
  const [coverage, setCoverage] = useState(null);
  const [refs, setRefs] = useState(null);
  useEffect(() => {
    api.coverage().then(setCoverage).catch(() => {});
    api.healthyReferences().then(setRefs).catch(() => {});
  }, []);
  const crops = coverage && Array.isArray(coverage.crops) ? coverage.crops : null;
  const refFor = (name) => {
    const list = refs && Array.isArray(refs.crops) ? refs.crops : [];
    const key = slug(name).slice(0, 5);
    return list.find((r) => slug(r.crop_key).startsWith(key));
  };

  return (
    <>
      <section className="hero">
        <div className="container hero__grid">
          <div className="hero__copy">
            <p className="eyebrow">AI plant-disease detection</p>
            <h1>Spot plant disease early.<br /><em>Know what to do next.</em></h1>
            <p className="hero__lead">Photograph a leaf. Two independently trained models analyse it, a reference library checks them, and Plantify tells you plainly when it is <strong>not</strong> sure.</p>
            <div className="hero__cta">
              <Link className="btn btn--lg" to="/register">Create a free account</Link>
              <Link className="btn btn--lg btn--ghost" to="/login">Sign in</Link>
            </div>
            <ul className="hero__points">
              <li><Icon name="check" size={18} />Create an account in a minute: a username, an email and a password</li>
              <li><Icon name="check" size={18} />Your photographs are not stored unless you opt in</li>
            </ul>
          </div>
          <div className="hero__art" aria-hidden="true"><Botanical /></div>
        </div>
      </section>

      <section className="container section" aria-labelledby="how-title">
        <p className="eyebrow">How it works</p>
        <h2 id="how-title" className="section__title">From a photo to a plan in three steps</h2>
        <ol className="steps3">
          <li><span className="steps3__icon"><Icon name="camera" size={26} /></span><strong>Take or upload a photo</strong><p>One leaf, in focus, in daylight. Plantify checks the photo first and tells you how to improve it.</p></li>
          <li><span className="steps3__icon"><Icon name="detect" size={26} /></span><strong>Two models, one checked answer</strong><p>ViT-B/16 and MobileNetV2 vote. Reference photographs and the knowledge base are consulted before anything is confirmed.</p></li>
          <li><span className="steps3__icon"><Icon name="assistant" size={26} /></span><strong>Read the guidance, ask the assistant</strong><p>Symptoms, prevention and treatment notes with their sources — and an assistant that cites them.</p></li>
        </ol>
      </section>

      <section className="band" aria-labelledby="honest-title">
        <div className="container">
          <p className="eyebrow">Honest by design</p>
          <h2 id="honest-title" className="section__title">Five outcomes, never a forced guess</h2>
          <ul className="tiergrid">
            {TIERS.map(([name, kind, text]) => <li key={name} className={`tiercard tiercard--${kind}`}><strong>{name}</strong><span>{text}</span></li>)}
          </ul>
          <p className="muted small">Accuracy figures, and the difference between laboratory and real-world results, are published on the <Link to="/compare">Models</Link> page.</p>
        </div>
      </section>

      <section className="container section" aria-labelledby="crops-title">
        <p className="eyebrow">Coverage</p>
        <h2 id="crops-title" className="section__title">{crops ? `${coverage.n_crops} crops, ${coverage.n_classes} crop / condition classes` : "Supported crops"}</h2>
        {crops ? (
          <div className="crop-grid">
            {crops.map((c) => {
              const r = refFor(c.crop);
              const n = c.conditions.length + (c.has_healthy_class ? 1 : 0);
              return (
                <div className="crop-tile" key={c.crop}>
                  {r ? <img src={api.assetUrl(r.image_url)} alt={`Healthy ${c.crop} leaf (reference photograph)`} loading="lazy" width="140" height="76" /> : <div style={{ height: 76, background: "var(--sand)" }} aria-hidden="true" />}
                  <div><strong>{c.crop}</strong><span>{n} {n === 1 ? "class" : "classes"}</span></div>
                </div>
              );
            })}
          </div>
        ) : <p className="muted">The crop list could not be loaded right now.</p>}
        <p className="muted small">Plantify can only name the conditions it was trained on. A photograph of any other plant cannot be diagnosed — and it will say so.</p>
      </section>

      <section className="container section privacy" id="privacy" aria-labelledby="priv-title">
        <div className="privacy__grid">
          <div>
            <p className="eyebrow">Privacy</p>
            <h2 id="priv-title" className="section__title">Your records belong to you</h2>
            <p>Plantify keeps the results of your analyses, your assistant conversations and a short activity log in your own account. Photographs are processed and discarded unless you choose to keep them. You can export or permanently delete everything at any time.</p>
          </div>
          <ul className="privacy__list">
            <li><Icon name="lock" size={20} /><span><strong>One-time codes only</strong> Codes are stored hashed, expire in minutes and work once.</span></li>
            <li><Icon name="image" size={20} /><span><strong>Photos are opt-in</strong> Kept only if you switch on image retention.</span></li>
            <li><Icon name="trash" size={20} /><span><strong>Delete anytime</strong> Account deletion removes your history, conversations and files.</span></li>
          </ul>
        </div>
      </section>

      <section className="container section ctaband">
        <h2>Ready to look at your first leaf?</h2>
        <Link className="btn btn--lg btn--light" to="/register">Create a free account</Link>
      </section>
    </>
  );
}
