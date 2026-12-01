import { Link } from 'react-router-dom'
import ProjectsTable from '../components/ProjectsTable'
import { useProjects } from '../lib/hooks'

export default function ProjectsPage() {
  const { projects, reload } = useProjects(200)
  return (
    <>
      <header className="page-head">
        <div>
          <h1>Projects</h1>
          <p>Every clip you've uploaded. Media is deleted after 24 hours; the record stays here.</p>
        </div>
        <Link to="/" className="btn btn-primary">
          New upload
        </Link>
      </header>
      {projects ? <ProjectsTable projects={projects} showCreated onDeleted={reload} /> : <div className="empty">Loading…</div>}
    </>
  )
}
