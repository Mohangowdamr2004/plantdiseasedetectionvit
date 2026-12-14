import { useEffect, useRef, useState } from "react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext.jsx";
import Avatar from "./Avatar.jsx";
import Icon from "./Icon.jsx";

// One navigation for every screen size, from the same list:
//   >= 1024 px  fixed sidebar with the account card at the bottom
//   <  1024 px  top bar (brand, account menu, menu button for the full list) and, below 720 px, a bottom tab bar with the five main destinations
const MAIN = [
  ["/", "Dashboard", "dashboard"],
  ["/detect", "Detect", "detect"],
  ["/capture", "Camera", "camera"],
  ["/assistant", "Assistant", "assistant"],
  ["/history", "History", "history"],
  ["/analytics", "Analytics", "chart"],
];
const LEARN = [
  ["/compare", "Models", "models"],
  ["/about", "About", "about"],
];
const TABS = [["/", "Home", "dashboard"], ["/detect", "Detect", "detect"], ["/assistant", "Assistant", "assistant"], ["/history", "History", "history"], ["/profile", "Profile", "user"]];

function NavItem({ to, label, icon, onClick }) {
  return (
    <NavLink to={to} end={to === "/"} onClick={onClick} className={({ isActive }) => (isActive ? "active" : undefined)}>
      <Icon name={icon} />
      <span>{label}</span>
    </NavLink>
  );
}

export default function Navbar() {
  const { user, signOut } = useAuth();
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const [open, setOpen] = useState(false);
  const [menu, setMenu] = useState(false);
  const menuRef = useRef(null);
  useEffect(() => { setOpen(false); setMenu(false); }, [pathname]);
  useEffect(() => {
    if (!menu) return undefined;
    const close = (e) => { if (menuRef.current && !menuRef.current.contains(e.target)) setMenu(false); };
    const esc = (e) => { if (e.key === "Escape") setMenu(false); };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", esc); };
  }, [menu]);

  const out = async () => { setMenu(false); await signOut(); navigate("/", { replace: true }); };
  const links = [...MAIN, ...(user && user.role === "admin" ? [["/admin", "Admin", "shield"]] : [])];

  return (
    <>
      <header className="navbar">
        <div className="navbar__inner">
          <NavLink to="/" className="brand" onClick={() => setOpen(false)}>
            <span className="brand__mark"><img src="/leaf.svg" alt="" width="22" height="22" /></span>
            <span>Plantify</span>
          </NavLink>
          <div className="navbar__actions">
            {user && (
              <div className="usermenu" ref={menuRef}>
                <button className="usermenu__btn" aria-haspopup="menu" aria-expanded={menu} aria-label={`Account menu for ${user.full_name}`} onClick={() => setMenu(!menu)}>
                  <Avatar user={user} size={36} />
                </button>
                {menu && (
                  <div className="usermenu__panel" role="menu">
                    <p className="usermenu__who"><strong>{user.full_name}</strong><span>@{user.username}</span></p>
                    <Link role="menuitem" to="/profile"><Icon name="user" size={18} />Profile</Link>
                    <Link role="menuitem" to="/settings"><Icon name="settings" size={18} />Settings</Link>
                    <button role="menuitem" onClick={out}><Icon name="logout" size={18} />Sign out</button>
                  </div>
                )}
              </div>
            )}
            <button className="navbar__toggle" aria-label="Toggle navigation" aria-expanded={open} onClick={() => setOpen(!open)}>
              <span /><span /><span />
            </button>
          </div>
        </div>
        <nav className={`navbar__links ${open ? "is-open" : ""}`} aria-label="Main">
          <p className="navbar__group">Workspace</p>
          {links.map(([to, label, icon]) => <NavItem key={to} to={to} label={label} icon={icon} onClick={() => setOpen(false)} />)}
          <p className="navbar__group">Learn</p>
          {LEARN.map(([to, label, icon]) => <NavItem key={to} to={to} label={label} icon={icon} onClick={() => setOpen(false)} />)}
          {user && (
            <>
              <p className="navbar__group navbar__group--mobile">Account</p>
              <span className="navbar__mobile-only"><NavItem to="/profile" label="Profile" icon="user" onClick={() => setOpen(false)} /></span>
              <span className="navbar__mobile-only"><NavItem to="/settings" label="Settings" icon="settings" onClick={() => setOpen(false)} /></span>
            </>
          )}
        </nav>
        {user && (
          <div className="navbar__account">
            <Link to="/profile" className="navbar__user">
              <Avatar user={user} size={40} />
              <span><strong>{user.full_name}</strong><small>{user.profile && user.profile.farming_role_label ? user.profile.farming_role_label : "Plantify member"}</small></span>
            </Link>
            <div className="navbar__account-actions">
              <Link to="/settings" aria-label="Settings" title="Settings"><Icon name="settings" size={18} /></Link>
              <button onClick={out} aria-label="Sign out" title="Sign out"><Icon name="logout" size={18} /></button>
            </div>
          </div>
        )}
        <p className="navbar__note">Decision support only — not a replacement for a local agricultural extension service.</p>
      </header>
      {user && (
        <nav className="tabbar" aria-label="Primary">
          {TABS.map(([to, label, icon]) => (
            <NavLink key={to} to={to} end={to === "/"} className={({ isActive }) => (isActive ? "active" : undefined)}>
              <Icon name={icon} size={22} /><span>{label}</span>
            </NavLink>
          ))}
        </nav>
      )}
    </>
  );
}
