import { useState } from 'react'
import { credits } from '../lib/format'
import { useAccount, useDisplayName } from '../lib/hooks'

export default function SettingsPage() {
  const account = useAccount()
  const { name, save } = useDisplayName()
  const [draft, setDraft] = useState(name)

  return (
    <>
      <header className="page-head">
        <div>
          <h1>Settings</h1>
          <p>Single-user local workspace.</p>
        </div>
      </header>

      <section className="card">
        <h2>Profile</h2>
        <form
          style={{ display: 'flex', gap: 10 }}
          onSubmit={(e) => {
            e.preventDefault()
            save(draft.trim())
          }}
        >
          <input className="text-input" placeholder="Display name" value={draft} onChange={(e) => setDraft(e.target.value)} aria-label="Display name" />
          <button className="btn" type="submit" disabled={draft.trim() === name}>
            Save
          </button>
        </form>
      </section>

      <section className="card">
        <h2>Plan & credits</h2>
        <dl className="kv">
          <dt>Monthly limit</dt>
          <dd>{account ? `${credits(account.credits_limit)} credits` : '—'}</dd>
          <dt>Used this month</dt>
          <dd>{account ? `${credits(account.credits_used)} credits` : '—'}</dd>
          <dt>Rates</dt>
          <dd>Fast 1 · Balanced 2 · Studio 5 credits per minute of video</dd>
          <dt>Upgrade</dt>
          <dd>
            Billing isn't connected. Raise <code>MONTHLY_CREDIT_LIMIT</code> in <code>backend/.env</code>.
          </dd>
        </dl>
      </section>

      <section className="card">
        <h2>AI engine</h2>
        <dl className="kv">
          <dt>Inpainting</dt>
          <dd>
            {account == null ? '—' : account.inpaint_engine === 'gemini' ? (
              <span className="pill pill-blue">Gemini for Balanced/Studio, local LaMa for Fast and fallback</span>
            ) : (
              <span className="pill pill-green">Local LaMa: runs on this Mac</span>
            )}
          </dd>
          <dt>Local model</dt>
          <dd>
            {account == null ? '—' : account.lama_ready ? (
              <>
                <code>big-lama</code> ready
              </>
            ) : (
              <span className="pill pill-red">Missing: run scripts/download_models.sh</span>
            )}
          </dd>
          <dt>Upscaling</dt>
          <dd>
            {account == null ? '—' : account.enhance_ready ? (
              <>
                <code>Real-ESRGAN</code> fast (animevideo v3) + best (general v3) ready
              </>
            ) : (
              <span className="pill pill-red">Missing: run scripts/download_models.sh</span>
            )}
          </dd>
          <dt>Face restoration</dt>
          <dd>
            {account == null ? '—' : account.faces_ready ? (
              <>
                <code>GFPGAN v1.4</code> + RetinaFace ready
              </>
            ) : (
              <span className="pill pill-red">Missing: run scripts/download_models.sh</span>
            )}
          </dd>
          <dt>Gemini</dt>
          <dd>
            {account == null ? '—' : account.gemini_enabled ? (
              <>
                Key set · <code>{account.gemini_model}</code>
              </>
            ) : (
              'No API key'
            )}
          </dd>
          <dt>Switch engine</dt>
          <dd>
            Set <code>INPAINT_ENGINE=lama</code> or <code>gemini</code> in <code>backend/.env</code> and restart the API.
          </dd>
        </dl>
      </section>

      <section className="card">
        <h2>Storage</h2>
        <dl className="kv">
          <dt>File retention</dt>
          <dd>{account ? `${account.file_ttl_hours} hours` : '—'}</dd>
          <dt>Max upload</dt>
          <dd>{account ? `${account.max_upload_mb} MB` : '—'}</dd>
        </dl>
      </section>
    </>
  )
}
