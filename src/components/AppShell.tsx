import { useEffect, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { Logo } from "../components/Logo";
import { checkHealth } from "../api/client";

interface AppShellProps {
  children: ReactNode;
}

const HEALTH_CHECK_INTERVAL_MS = 30_000;

export function AppShell({ children }: AppShellProps) {
  const [backendOnline, setBackendOnline] = useState(true);

  useEffect(() => {
    let cancelled = false;

    const check = async () => {
      const ok = await checkHealth();
      if (!cancelled) setBackendOnline(ok);
    };

    check();
    const interval = window.setInterval(check, HEALTH_CHECK_INTERVAL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(interval);
    };
  }, []);

  return (
    <div className="min-h-screen bg-black text-white font-sans">
      <header className="border-b border-white/5 bg-black/90 backdrop-blur-md sticky top-0 z-40">
        <div className="max-w-6xl mx-auto px-5 sm:px-8 h-[72px] flex items-center justify-between">
          <Link to="/" className="text-white shrink-0">
            <Logo size="md" />
          </Link>
          <nav className="flex items-center gap-6 text-[13px] font-medium text-white/75">
            <Link to="/" className="hover:text-white transition-colors">
              Home
            </Link>
            <Link to="/analyze" className="hover:text-white transition-colors">
              Analyze Media
            </Link>
          </nav>
        </div>
      </header>
      {!backendOnline && (
        <div className="bg-amber-500/10 border-b border-amber-500/30 text-amber-200 text-xs sm:text-sm text-center py-2 px-4">
          Backend service is unreachable — analysis and report loading may fail until it comes back online.
        </div>
      )}
      <main>{children}</main>
    </div>
  );
}
