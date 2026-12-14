import { useEffect } from "react";
import { Link, useLocation } from "react-router-dom";

export default function About() {
  const { hash } = useLocation();
  useEffect(() => { if (hash) { const el = document.getElementById(hash.slice(1)); if (el && el.scrollIntoView) el.scrollIntoView(); } }, [hash]);
  return (
    <section className="container narrow prose">
      <div className="page-head">
        <h1>About Plantify</h1>
        <p className="muted">
          Plantify is a final-year project: an AI-assisted plant disease detection system with a source-grounded assistant. It classifies a leaf photograph with two trained models,
          says how far the evidence goes, and explains the result from a curated knowledge base. The supported crops are listed on the <Link to="/">home page</Link>.
        </p>
      </div>

      <h2>What it does</h2>
      <ul className="feature-list">
        <li><strong>Two models, one decision</strong>ViT-B/16 (primary, attention-rollout maps) and MobileNetV2 (secondary, Grad-CAM) are fused; each result is Confirmed, Probable, Uncertain, Possibly unsupported or Unsuitable image.</li>
        <li><strong>Checks before it answers</strong>Photo quality, plant presence and similarity to the supported leaf photographs are checked first; a photograph that fails gets no disease label.</li>
        <li><strong>Evidence, not just a label</strong>The result is compared with similar reference photographs and with cited passages from the knowledge base; guidance (symptoms, causes, treatment, prevention) appears only for a Confirmed result.</li>
        <li><strong>Maps are not lesion maps</strong>A highlighted region influenced the model's score. It is not a confirmed infected area, and no infected-area percentage is computed.</li>
        <li><strong>A retrieval-only assistant</strong>It returns knowledge-base text verbatim with its source, or says it has nothing. It generates no text and gives no chemical dosages.</li>
      </ul>

      <h2>How a photograph is processed</h2>
      <ol>
        <li>Upload or capture (JPG, PNG or WEBP, up to 8 MB); a fast photo check gives advice before any model runs.</li>
        <li>Quality and plant-presence gates, then ViT-B/16 and MobileNetV2 on the whole photograph and two centre crops.</li>
        <li>Log-linear fusion of the two calibrated models; the fused confidence is compared with a confirmation threshold, and two veto-only safety checks can downgrade a confirmation.</li>
        <li>Similar reference photographs and knowledge-base passages are retrieved from a local vector database (Qdrant, embedded) to support or question the result.</li>
        <li>The page shows the tier, each model's own scores, the evidence with its sources, and where each model looked.</li>
      </ol>

      <h2>Honest limitations</h2>
      <ul>
        <li>Laboratory-style leaf photographs are classified almost perfectly, but real field photographs are much harder. On the development set of real photographs the fused models are right about 80 % of the time (about 71 % on two collections they never saw in training); a result is <em>confirmed</em> only when the evidence is strong (about 98 % correct among confirmed results in development, for about 16 % of photographs). These are development figures, not an independent real-world accuracy. See the <Link to="/compare">Models</Link> page.</li>
        <li>The classifier itself cannot tell whether a photo is a leaf, and only knows its 36 classes. The extra image checks reduce but do not eliminate wrong or unrelated-image diagnoses, and they also reject many genuine field photographs of supported crops (see the evaluation in the documentation). Confidence is a model score: it is not a calibrated probability, it is not accuracy, and it does not say how much of the plant is affected.</li>
        <li>The assistant covers only what is in the knowledge base, which has not been reviewed by an agronomist, and gives no chemical dosages. Consult a local agricultural extension service before treating crops.</li>
        <li>Plantify analyses photographs that you upload or capture. It does not monitor a field continuously and uses no sensor data.</li>
        <li>A learned (RNN) chatbot trained on Kisan Call Centre data is <strong>not</strong> part of this version: no verified KCC dataset was available.</li>
      </ul>

      <h2 id="privacy">Accounts and privacy</h2>
      <ul>
        <li><strong>Sign-in.</strong> You sign in with a username (or email address) and a password. The password is stored only as a salted Argon2id hash, failed sign-ins are rate-limited, and changing the password signs your other devices out. Plantify sends no emails; if you forget the password, the administrator sets a new one. Codes are stored only as keyed hashes, expire after ten minutes, work once and are limited to five wrong attempts.</li>
        <li><strong>What is stored in your account.</strong> Your name, username, email address, password hash, language and optional profile details; the result of each analysis you run (crop, condition, outcome, confidence, each model's score, processing time); your assistant conversations (with the sources that were really retrieved); and a short activity log. Plaintext passwords and session secrets are never recorded.</li>
        <li><strong>Photographs.</strong> A photograph is analysed in memory and discarded. It is kept only if you switch on image retention in Settings <em>and</em> tick the option for that analysis; it is then stored re-encoded, without camera metadata, in private storage that only you can open.</li>
        <li><strong>Retention.</strong> Expired codes and sessions are deleted within hours; the activity log after 12 months; the security audit log (which holds no contact details) after about 13 months. Your results and conversations stay until you remove them or delete the account.</li>
        <li><strong>Your control.</strong> You can edit your profile, remove single results or conversations, download all your data, and permanently delete the account (confirmed with a fresh code). Deletion removes your records and files; backups made before the deletion are rotated out within 14 snapshots.</li>
        <li><strong>Feedback you send</strong> (“this prediction is wrong”) is stored as pending, never used to retrain anything automatically, and is deleted with your account.</li>
      </ul>

      <h2>Technology</h2>
      <p>PyTorch and Hugging Face Transformers for the models, Qdrant (embedded) with BGE-small text embeddings and CLIP + ViT image embeddings for retrieval, Flask for the REST API, React (Vite) for this interface.
        Evaluation numbers are on the <Link to="/compare">Models</Link> page.</p>
    </section>
  );
}
