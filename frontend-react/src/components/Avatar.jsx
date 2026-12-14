import { useState } from "react";
import { api } from "../api/client.js";

export const initialsOf = (name) => String(name || "?").trim().split(/\s+/).slice(0, 2).map((p) => p[0]).join("").toUpperCase() || "?";

// The profile photo is served only to its owner (GET /api/account/photo); `version` busts the browser cache after a change.
export default function Avatar({ user, size = 40, version = 0 }) {
  const [failed, setFailed] = useState(false);
  const has = user && user.profile && user.profile.has_photo && !failed;
  return (
    <span className="avatar-pic" style={{ width: size, height: size, fontSize: Math.max(11, size * 0.38) }}>
      {has ? <img src={api.account.photoUrl(version)} alt="" width={size} height={size} onError={() => setFailed(true)} /> : <span aria-hidden="true">{initialsOf(user && user.full_name)}</span>}
    </span>
  );
}
