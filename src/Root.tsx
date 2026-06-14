import { useState, useCallback } from "react";
import { AnimatePresence, motion } from "motion/react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import App from "./App";
import { IntroSplash } from "./components/IntroSplash";
import AnalyzePage from "./pages/AnalyzePage";
import ReportPage from "./pages/ReportPage";

export default function Root() {
  const [introComplete, setIntroComplete] = useState(false);
  const handleIntroComplete = useCallback(() => setIntroComplete(true), []);

  return (
    <>
      <AnimatePresence mode="wait">
        {!introComplete && <IntroSplash onComplete={handleIntroComplete} />}
      </AnimatePresence>

      {introComplete && (
        <motion.div
          key="site"
          className="site-reveal"
          initial={{ opacity: 0, y: 28, filter: "blur(12px)" }}
          animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
          transition={{
            duration: 1.1,
            ease: [0.22, 1, 0.36, 1],
            opacity: { duration: 0.9 },
          }}
        >
          <BrowserRouter>
            <Routes>
              <Route path="/" element={<App />} />
              <Route path="/analyze" element={<AnalyzePage />} />
              <Route path="/report/:scanId" element={<ReportPage />} />
            </Routes>
          </BrowserRouter>
        </motion.div>
      )}
    </>
  );
}
