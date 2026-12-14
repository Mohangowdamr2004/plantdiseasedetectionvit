import { useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { api } from "../api/client.js";
import { useAuth } from "../auth/AuthContext.jsx";
import Avatar from "../components/Avatar.jsx";
import { Ring } from "../components/Charts.jsx";
import Icon from "../components/Icon.jsx";
import { when } from "../components/tier.jsx";
import { ErrorBanner, Spinner } from "../components/widgets.jsx";
import { LANGUAGES, ROLE_LABELS } from "../constants.js";

export default function Profile() {
  const { user, setUser, signOut } = useAuth();
  const navigate = useNavigate();
  const [crops, setCrops] = useState(null);
  const [form, setForm] = useState(null);
  const [busy, setBusy] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState(null);
  const [photoBusy, setPhotoBusy] = useState(false);
  const [photoVersion, setPhotoVersion] = useState(Date.now());
  const fileRef = useRef(null);

  useEffect(() => { api.account.options().then((o) => setCrops(o.crops)).catch(setError); }, []);
  useEffect(() => {
    if (user) setForm({ full_name: user.full_name, language: user.profile.language, farming_role: user.profile.farming_role || "", country: user.profile.country || "", state: user.profile.state || "",
      district: user.profile.district || "", preferred_crops: user.profile.preferred_crops });
  }, [user && user.id]); // eslint-disable-line react-hooks/exhaustive-deps
  if (!user || !form) return <section className="container"><Spinner label="Loading your profile…" /></section>;

  const set = (k, v) => { setSaved(false); setForm((f) => ({ ...f, [k]: v })); };
  const toggleCrop = (c) => set("preferred_crops", form.preferred_crops.includes(c) ? form.preferred_crops.filter((x) => x !== c) : [...form.preferred_crops, c]);
  const dirty = JSON.stringify(form) !== JSON.stringify({ full_name: user.full_name, language: user.profile.language, farming_role: user.profile.farming_role || "", country: user.profile.country || "",
    state: user.profile.state || "", district: user.profile.district || "", preferred_crops: user.profile.preferred_crops });

  const save = async (e) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true); setError(null);
    try {
      const updated = await api.account.updateProfile({ full_name: form.full_name, language: form.language, farming_role: form.farming_role || null, country: form.country || null,
        state: form.state || null, district: form.district || null, preferred_crops: form.preferred_crops });
      setUser(updated);
      setSaved(true);
    } catch (err) { setError(err); } finally { setBusy(false); }
  };
  const onPhoto = async (file) => {
    if (!file) return;
    setPhotoBusy(true); setError(null);
    try { await api.account.uploadPhoto(file); const fresh = await api.auth.me(); setUser(fresh.user); setPhotoVersion(Date.now()); }
    catch (err) { setError(err); } finally { setPhotoBusy(false); if (fileRef.current) fileRef.current.value = ""; }
  };
  const removePhoto = async () => {
    setPhotoBusy(true); setError(null);
    try { await api.account.removePhoto(); const fresh = await api.auth.me(); setUser(fresh.user); setPhotoVersion(Date.now()); } catch (err) { setError(err); } finally { setPhotoBusy(false); }
  };
  const comp = user.profile_completion;

  return (
    <section className="container">
      <div className="page-head"><h1>Your profile</h1><p className="muted">Only your name is required. The rest helps Plantify tailor its advice, and you can change or clear any of it.</p></div>
      <ErrorBanner error={error} />
      <div className="profile">
        <aside className="card profile__side">
          <div className="profile__photo">
            <Avatar user={user} size={112} version={photoVersion} />
            <div className="profile__photo-actions">
              <button className="btn btn--ghost" onClick={() => fileRef.current && fileRef.current.click()} disabled={photoBusy}><Icon name="image" size={18} />{user.profile.has_photo ? "Change photo" : "Add photo"}</button>
              {user.profile.has_photo && <button className="link" onClick={removePhoto} disabled={photoBusy}>Remove photo</button>}
              <input ref={fileRef} type="file" accept="image/jpeg,image/png,image/webp" hidden aria-label="Profile photo" onChange={(e) => onPhoto(e.target.files[0])} />
            </div>
            <p className="muted small">JPEG, PNG or WebP, up to 2 MB. It is cropped to a square, stripped of camera metadata, and visible only to you.</p>
          </div>
          <h2 className="profile__name">{user.full_name}</h2>
          <ul className="profile__facts">
            <li><Icon name="user" size={18} /><span>@{user.username}</span></li>
            <li><Icon name="mail" size={18} /><span>{user.email}</span></li>
            <li><Icon name="history" size={18} /><span>Member since {new Date(user.created_at * 1000).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" })}</span></li>
          </ul>
          <div className="profile__completion"><Ring percent={comp.percent} size={64} /><div><strong>Profile {comp.percent}% complete</strong>{comp.missing.length > 0 && <p className="small muted">Missing: {comp.missing.join(", ")}</p>}</div></div>
          <p className="small"><Link to="/settings">Change username, email or password; manage sessions and your data →</Link></p>
          <button className="btn btn--ghost btn--block" onClick={async () => { await signOut(); navigate("/", { replace: true }); }}><Icon name="logout" size={18} />Sign out</button>
        </aside>

        <form className="card profile__form" onSubmit={save} noValidate>
          <h2>Personal details</h2>
          <label className="field"><span>Full name</span><input value={form.full_name} onChange={(e) => set("full_name", e.target.value)} maxLength={100} required autoComplete="name" /></label>
          <div className="field-row">
            <label className="field"><span>Preferred language</span><select value={form.language} onChange={(e) => set("language", e.target.value)}>{LANGUAGES.map(([c, l]) => <option key={c} value={c}>{l}</option>)}</select></label>
            <label className="field"><span>Farming role <small className="muted">(optional)</small></span>
              <select value={form.farming_role} onChange={(e) => set("farming_role", e.target.value)}><option value="">Prefer not to say</option>{Object.entries(ROLE_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}</select></label>
          </div>
          <h2>Location <small className="muted">(optional)</small></h2>
          <div className="field-row">
            <label className="field"><span>Country</span><input value={form.country} onChange={(e) => set("country", e.target.value)} maxLength={80} /></label>
            <label className="field"><span>State / region</span><input value={form.state} onChange={(e) => set("state", e.target.value)} maxLength={80} /></label>
            <label className="field"><span>District</span><input value={form.district} onChange={(e) => set("district", e.target.value)} maxLength={80} /></label>
          </div>
          <h2>Crops you care about <small className="muted">(optional)</small></h2>
          {!crops ? <Spinner label="Loading crops…" /> : (
            <div className="chips chips--select" role="group" aria-label="Preferred crops">
              {crops.map((c) => <button type="button" key={c} className={`chip ${form.preferred_crops.includes(c) ? "is-on" : ""}`} aria-pressed={form.preferred_crops.includes(c)} onClick={() => toggleCrop(c)}>{form.preferred_crops.includes(c) && <Icon name="check" size={15} />}{c}</button>)}
            </div>
          )}
          <div className="form-actions">
            <button className="btn btn--lg" type="submit" disabled={busy || !dirty || !form.full_name.trim()}>{busy ? "Saving…" : "Save changes"}</button>
            {saved && !dirty && <span className="saved" role="status"><Icon name="check" size={18} /> Saved {when(Date.now() / 1000)}</span>}
          </div>
        </form>
      </div>
    </section>
  );
}
