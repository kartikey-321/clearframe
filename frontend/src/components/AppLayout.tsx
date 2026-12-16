import { Clock, LayoutGrid, Settings, Upload } from 'lucide-react'
import { Link, NavLink, Outlet } from 'react-router-dom'
import { credits } from '../lib/format'
import { useAccount } from '../lib/hooks'
import { LogoMark } from './common'

const NAV = [
  { to: '/', label: 'New upload', icon: Upload, end: true },
  { to: '/projects', label: 'Projects', icon: LayoutGrid },
  { to: '/history', label: 'History', icon: Clock },
  { to: '/settings', label: 'Settings', icon: Settings },
]

export default function AppLayout() {
  const account = useAccount()
  const pct = account ? Math.min(1, account.credits_used / Math.max(account.credits_limit, 0.01)) : 0

  return (
    <div className="shell">
      <aside className="sidebar">
        <Link to="/" className="logo">
          <LogoMark />
          Clearframe
        </Link>
        <nav className="nav">
          {NAV.map(({ to, label, icon: Icon, end }) => (
            <NavLink key={to} to={to} end={end}>
              <Icon size={17} />
              {label}
            </NavLink>
          ))}
        </nav>
        <div className="credits-card">
          <div className="label">Monthly credits</div>
          <div className="value">
            {account ? `${credits(account.credits_used)} / ${credits(account.credits_limit)}` : '— / —'}
          </div>
          <div className="meter">
            <div style={{ width: `${pct * 100}%` }} />
          </div>
          <Link to="/settings">Upgrade plan</Link>
        </div>
      </aside>
      <main className="main">
        <Outlet />
      </main>
    </div>
  )
}
