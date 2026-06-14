import React, { useState, useEffect, useRef, useMemo } from "react";
import { Link } from "react-router-dom";
import { motion, AnimatePresence } from "motion/react";
import {
  Fingerprint,
  Scale,
  Newspaper,
  Briefcase,
  Volume2,
  Eye,
  CheckCircle2,
  Cpu,
  Download,
  Info,
  ChevronRight,
  ChevronDown,
  ExternalLink
} from "lucide-react";

import heroVortexVideo from "../assets/Untitled design (online-video-cutter.com).mp4";
import { Logo } from "./components/Logo";

import {
  EXPLAINER_VECTORS,
} from "./data";

interface GlowCardProps {
  number: string;
  label: string;
  delay?: number;
  direction?: 'left' | 'right';
}

function StarField() {
  const stars = useMemo(
    () =>
      Array.from({ length: 90 }, (_, i) => ({
        id: i,
        left: `${Math.random() * 100}%`,
        top: `${Math.random() * 100}%`,
        opacity: 0.15 + Math.random() * 0.55,
        duration: 3 + Math.random() * 6,
        delay: Math.random() * 6,
        size: Math.random() > 0.88 ? 2 : 1,
      })),
    []
  );

  return (
    <div className="star-field" aria-hidden="true">
      {stars.map((star) => (
        <span
          key={star.id}
          className="star"
          style={{
            left: star.left,
            top: star.top,
            width: star.size,
            height: star.size,
            opacity: star.opacity,
            ["--duration" as string]: `${star.duration}s`,
            ["--delay" as string]: `${star.delay}s`,
            ["--opacity" as string]: String(star.opacity),
          }}
        />
      ))}
    </div>
  );
}

function GlowCard({ number, label, delay = 0, direction = 'left' }: GlowCardProps) {
  const cardRef = useRef<HTMLDivElement>(null);
  const [coords, setCoords] = useState({ x: 0, y: 0 });
  const [isHovered, setIsHovered] = useState(false);

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!cardRef.current) return;
    const rect = cardRef.current.getBoundingClientRect();
    setCoords({
      x: e.clientX - rect.left,
      y: e.clientY - rect.top
    });
  };

  const initialX = direction === 'left' ? -80 : 80;

  return (
    <motion.div
      ref={cardRef}
      initial={{ opacity: 0, x: initialX }}
      whileInView={{ opacity: 1, x: 0 }}
      viewport={{ once: false, amount: 0.1 }}
      transition={{ type: "tween", ease: "easeOut", duration: 0.6, delay }}
      onMouseMove={handleMouseMove}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
      className="relative overflow-hidden border border-white/5 bg-zinc-950/40 p-8 sm:p-10 transition-all rounded"
      style={{
        minHeight: "180px"
      }}
    >
      {/* Interactive Blue Glow Spotlight */}
      <div
        className="pointer-events-none absolute inset-0 transition-opacity duration-300"
        style={{
          opacity: isHovered ? 1 : 0,
          background: `radial-gradient(220px circle at ${coords.x}px ${coords.y}px, rgba(0, 209, 255, 0.12), transparent 80%)`
        }}
      />
      
      {/* Laser Light Border reflection hover effect */}
      <div
        className="pointer-events-none absolute -inset-px transition-opacity duration-300 border border-electric-400/20 rounded"
        style={{
          opacity: isHovered ? 1 : 0,
          maskImage: `radial-gradient(150px circle at ${coords.x}px ${coords.y}px, white, transparent)`
        }}
      />

      {/* Content */}
      <div className="relative z-10 flex flex-col justify-between h-full space-y-4">
        <div className="text-4xl sm:text-5xl font-mono text-white tracking-tight font-medium flex items-center justify-between">
          <span>{number}</span>
          <span className="text-xs text-electric-400 font-bold tracking-widest font-mono select-none">✦</span>
        </div>
        <p className="text-xs uppercase tracking-[0.2em] text-zinc-400 font-mono leading-relaxed mt-2 max-w-[280px]">
          {label}
        </p>
      </div>
    </motion.div>
  );
}

export default function App() {
  const [activeVectorIndex, setActiveVectorIndex] = useState<number>(0);
  const [activeStep, setActiveStep] = useState<number>(2);
  
  // Waitlist form state
  const [waitlistEmail, setWaitlistEmail] = useState<string>("");
  const [waitlistRole, setWaitlistRole] = useState<string>("Journalist");
  const [waitlistSubmitted, setWaitlistSubmitted] = useState<boolean>(false);
  const [waitlistModalOpen, setWaitlistModalOpen] = useState<boolean>(false);
  const [activeToast, setActiveToast] = useState<string | null>(null);

  const triggerToast = (msg: string) => {
    setActiveToast(msg);
  };

  useEffect(() => {
    if (activeToast) {
      const timer = setTimeout(() => {
        setActiveToast(null);
      }, 4000);
      return () => clearTimeout(timer);
    }
  }, [activeToast]);

  return (
    <div className="min-h-screen bg-black text-white relative flex flex-col font-sans selection:bg-zinc-700 selection:text-white">
      
      {/* Decorative stars and faint high-tech lines (Pure Pure CSS, no image dependencies) */}
      <div className="absolute inset-0 forensics-grid opacity-30 pointer-events-none" />
      <div className="absolute top-[10%] left-[5%] w-[500px] h-[500px] bg-zinc-950/10 rounded-full blur-[140px] pointer-events-none" />
      <div className="absolute bottom-[20%] right-[10%] w-[400px] h-[400px] bg-zinc-950/20 rounded-full blur-[120px] pointer-events-none" />

      {/* Reference-style transparent header */}
      <header className="fixed top-0 left-0 right-0 z-50">
        <motion.div
          initial={{ y: -16, opacity: 0 }}
          animate={{ y: 0, opacity: 1 }}
          transition={{ duration: 0.6, ease: "easeOut" }}
          className="max-w-6xl mx-auto px-5 sm:px-8 h-[72px] flex items-center justify-between"
        >
          {/* Logo */}
          <a href="#" className="text-white shrink-0">
            <Logo size="md" />
          </a>

          {/* Center navigation */}
          <nav className="hidden md:flex items-center gap-7 lg:gap-9 text-[13px] font-medium text-white/85">
            <Link to="/analyze" className="hover:text-white transition-colors duration-300">
              Get Started
            </Link>
            <button className="flex items-center gap-1 hover:text-white transition-colors duration-300 cursor-pointer">
              Developers
              <ChevronDown className="w-3.5 h-3.5 opacity-60" />
            </button>
            <button className="flex items-center gap-1 hover:text-white transition-colors duration-300 cursor-pointer">
              Features
              <ChevronDown className="w-3.5 h-3.5 opacity-60" />
            </button>
            <button className="flex items-center gap-1 hover:text-white transition-colors duration-300 cursor-pointer">
              Resources
              <ChevronDown className="w-3.5 h-3.5 opacity-60" />
            </button>
          </nav>

          {/* Header CTA */}
          <button
            onClick={() => setWaitlistModalOpen(true)}
            className="btn-outline-pill px-5 py-2 text-[13px] font-medium text-white cursor-pointer shrink-0"
          >
            Join Waitlist
          </button>
        </motion.div>
      </header>

      <main className="flex-grow z-10">

        {/* Hero Section — matches reference design */}
        <section
          id="hero-section"
          className="relative min-h-screen flex flex-col items-center justify-center overflow-hidden"
        >
          {/* Vortex video background */}
          <div className="absolute inset-x-0 top-0 h-[min(72vh,680px)] pointer-events-none">
            <video
              autoPlay
              loop
              muted
              playsInline
              className="absolute inset-0 w-full h-full object-cover object-top hero-vortex-mask opacity-90"
              src={heroVortexVideo}
            />
            <div className="absolute inset-0 hero-vortex-overlay" />
          </div>

          {/* Star field + subtle grid */}
          <StarField />
          <div className="absolute inset-0 forensics-grid opacity-20 pointer-events-none" />

          {/* Hero content */}
          <div className="relative z-10 w-full max-w-3xl mx-auto px-5 sm:px-8 pt-28 pb-20 flex flex-col items-center text-center">
            {/* Early access badge */}
            <motion.div
              initial={{ opacity: 0, y: 16 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.6, ease: "easeOut" }}
              className="inline-flex items-center gap-2.5 rounded-full border border-white/10 bg-white/[0.04] backdrop-blur-sm px-4 py-2 mb-8 sm:mb-10"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-white/70 animate-pulse" />
              <span className="text-[13px] text-white/75 font-normal tracking-wide">
                The Infinity AI BuildFest 2026
              </span>
            </motion.div>

            {/* Main headline with shimmer */}
            <motion.h1
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.7, delay: 0.1, ease: "easeOut" }}
              className="shimmer-text text-[clamp(2.25rem,6vw,4.25rem)] font-semibold leading-[1.08] tracking-[-0.02em] text-white mb-6 sm:mb-7"
              data-text="DeepTrace Doesn't Detect Fakes. It Proves Them."
              
            >
              DeepTrace Doesn't Detect Fakes. 
              It Proves Them.
            </motion.h1>

            {/* Subheading */}
            <motion.p
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.7, delay: 0.22, ease: "easeOut" }}
              className="text-[15px] sm:text-base leading-[1.75] text-white/55 font-normal max-w-xl mx-auto mb-10 sm:mb-12"
            >
              With evidence any journalist, banker, or judge can act on. Five specialized AI agents examine media in parallel — a fusion engine weighs the evidence, and an LLM generates a forensic report in English and Bangla.
            </motion.p>

            {/* Primary CTA */}
            <motion.div
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.7, delay: 0.34, ease: "easeOut" }}
            >
              <Link
                to="/analyze"
                className="btn-waitlist-glow inline-flex items-center justify-center rounded-full bg-white text-black text-[15px] font-medium px-8 py-3.5 cursor-pointer hover:bg-white/95"
              >
                Get Started
              </Link>
            </motion.div>
          </div>
        </section>

        {/* High-Precision Global Metrics Wall - Replaces old about-section based on user's bento staggered layout images */}
        <section id="about-section" className="bg-black border-t border-b border-white/5 pt-28 pb-32 relative px-4 sm:px-6 lg:px-8">
          <div className="max-w-5xl mx-auto text-center space-y-4 mb-20">
            <span className="font-mono text-[9px] text-zinc-500 font-bold tracking-[0.3em] uppercase block">KEY METRICS AT A GLANCE</span>
            <motion.h3 
              initial={{ scale: 0.82, opacity: 0 }}
              whileInView={{ scale: 1, opacity: 1 }}
              viewport={{ once: false, margin: "-100px" }}
              transition={{ type: "spring", stiffness: 50, damping: 14, duration: 0.8 }}
              className="font-serif text-3xl sm:text-5xl text-white tracking-tight leading-tight max-w-3xl mx-auto"
            >
              Not a detector — an AI forensic <br />
              investigator that produces a <span className="text-white italic font-serif">case file</span>
            </motion.h3>
            <p className="text-zinc-500 text-xs sm:text-sm max-w-xl mx-auto leading-relaxed">
              Every existing tool outputs a classification score with no explanation. DeepTrace deploys five parallel forensic agents, cross-attention fusion, and LLM-generated reports — evidence suitable for legal, journalistic, and institutional use.
            </p>
          </div>

          {/* Staggered Masonry Bento Grid as requested, with cursor-interactive blue hover glows */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-x-8 gap-y-12 max-w-4xl mx-auto px-4 sm:px-6">
            
            {/* Left Column (Naturally Aligned) */}
            <div className="flex flex-col gap-12">
              <GlowCard 
                number=">90%" 
                label="Detection F1 Score on FaceForensics++ World-Class Accuracy Benchmark" 
                delay={0.1}
                direction="left"
              />
              <GlowCard 
                number="<5%" 
                label="False Positive Rate — Protecting the Innocent Matters Equally" 
                delay={0.3}
                direction="left"
              />
            </div>

            {/* Right Column (Staggered Offsets Like in the Images) */}
            <div className="flex flex-col gap-12 md:pt-16">
              <GlowCard 
                number="<30s" 
                label="Time-to-Verdict — Newsroom-Ready Speed for Breaking Stories" 
                delay={0.2}
                direction="right"
              />
              <GlowCard 
                number="5" 
                label="Parallel Forensic Agents — Multi-Dimensional Coverage" 
                delay={0.4}
                direction="right"
              />
            </div>

          </div>
        </section>
        <section id="workbench-section" className="py-24 max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 border-b border-white/5 relative">
          
          <div className="text-center max-w-3xl mx-auto mb-12 space-y-3">
            <h2 className="font-sans text-3xl sm:text-4xl text-white tracking-tight leading-tight">
              How does <span className="text-electric-400 font-medium">it work?</span>
            </h2>
            <p className="text-zinc-500 text-xs sm:text-xs uppercase tracking-widest font-mono">
              Upload → five agents → fusion → forensic report
            </p>
          </div>

          {/* Interactive Screen Display Box representing the user's provided screen layout */}
          <div className="relative w-full max-w-4xl mx-auto bg-zinc-950/60 border border-white/5 rounded-3xl overflow-hidden aspect-[16/10] sm:aspect-[16/9.5] flex items-center justify-center p-4">
            
            {/* Absolute moving glowing sky/teal wave-like backdrops mimicking the reference images */}
            <div className="absolute inset-0 pointer-events-none overflow-hidden opacity-50">
              {/* Dynamic glowing fuzzy circles simulating light leakage */}
              <div className="absolute top-[20%] left-[20%] w-[320px] h-[320px] bg-electric-500/10 rounded-full blur-[80px] animate-pulse" />
              <div className="absolute bottom-[10%] right-[10%] w-[400px] h-[400px] bg-electric-600/5 rounded-full blur-[100px]" />
              
              {/* Complex Wave Path SVG mimicking the sky blue wave trails */}
              <svg className="absolute inset-0 w-full h-full" viewBox="0 0 800 500" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path 
                  d="M -100 250 C 150 150, 250 400, 500 220 C 700 80, 800 380, 950 250" 
                  stroke="url(#electric_glow_grad)" 
                  strokeWidth="35" 
                  strokeLinecap="round" 
                  className="opacity-25"
                />
                <path 
                  d="M -50 280 C 180 120, 290 380, 520 200 C 720 90, 810 390, 960 280" 
                  stroke="url(#electric_glow_grad)" 
                  strokeWidth="12" 
                  strokeLinecap="round" 
                  className="opacity-40 animate-pulse"
                />
                <defs>
                  <linearGradient id="electric_glow_grad" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stopColor="#00d1ff" />
                    <stop offset="50%" stopColor="#00b8e6" />
                    <stop offset="100%" stopColor="#0099cc" />
                  </linearGradient>
                </defs>
              </svg>
            </div>

            {/* Simulated interactive grid backdrop */}
            <div className="absolute inset-0 forensics-grid opacity-10 pointer-events-none" />

            {/* Centered Mockup Screens with AnimatePresence */}
            <div className="relative z-10 w-full h-full flex items-center justify-center">
              <AnimatePresence mode="wait">
                {activeStep === 1 && (
                  <motion.div
                    key="step1"
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    transition={{ duration: 0.4 }}
                    className="relative w-full h-full flex items-center justify-center"
                  >
                    {/* Stacked Program/Case selection cards from Image 2 */}
                    <div className="relative w-[340px] h-[190px] flex items-center justify-center">
                      
                      {/* Back Layer Card */}
                      <div className="absolute bg-[#121212] border border-white/5 rounded-2xl p-4 w-[240px] h-[140px] shadow-2xl -rotate-12 -translate-x-12 opacity-45 transition-transform hover:-translate-y-2 hover:opacity-70">
                        <div className="flex justify-between items-start text-zinc-500 font-mono text-[8px]">
                          <span>MEDIA UPLOAD</span>
                          <span>✦</span>
                        </div>
                        <div className="mt-4">
                          <span className="text-zinc-600 block text-[9px] uppercase font-mono">File type</span>
                          <span className="text-white font-sans text-sm font-medium">Image / Video</span>
                        </div>
                      </div>

                      {/* Middle Layer Card */}
                      <div className="absolute bg-[#161616] border border-white/10 rounded-2xl p-4 w-[240px] h-[140px] shadow-2xl skew-x-2 -rotate-6 -translate-y-2 opacity-75 transition-transform hover:-translate-y-4">
                        <div className="flex justify-between items-start text-zinc-400 font-mono text-[8px]">
                          <span>PREPROCESS</span>
                          <span>✦✦</span>
                        </div>
                        <div className="mt-4">
                          <span className="text-zinc-500 block text-[9px] uppercase font-mono">Extraction</span>
                          <span className="text-white font-sans text-sm font-medium">Frames · Faces · Audio</span>
                        </div>
                      </div>

                      {/* Top Focus Card (Exactly styled like Gold capital card in Image 2) */}
                      <div className="absolute bg-zinc-950/90 border border-electric-500/30 rounded-2xl p-4 w-[250px] h-[145px] shadow-[0_15px_40px_rgba(0,0,0,0.8)] rotate-0 translate-x-4 flex flex-col justify-between transition-all hover:scale-105 hover:border-electric-500/50">
                        <div className="flex justify-between items-center">
                          <div className="flex gap-0.5">
                            <span className="w-1.5 h-1.5 bg-electric-400 rounded-full animate-pulse" />
                            <span className="w-1.5 h-1.5 bg-electric-400 rounded-full opacity-60" />
                            <span className="w-1.5 h-1.5 bg-zinc-700 rounded-full" />
                          </div>
                          <span className="text-[8px] font-mono tracking-widest text-electric-400 font-bold">SCAN ACTIVE</span>
                        </div>
                        <div>
                          <span className="text-zinc-500 block text-[8px] uppercase tracking-wider font-mono">Scan ID</span>
                          <div className="flex items-center justify-between mt-1">
                            <span className="text-white font-mono text-xs font-bold tracking-tight">a4f2b...7e91</span>
                            <span className="px-1.5 py-0.5 text-[7px] bg-electric-950 text-electric-400 font-mono rounded font-bold border border-electric-500/20 uppercase">VALIDATED</span>
                          </div>
                        </div>
                        <button className="w-full mt-2 py-2 bg-zinc-900 hover:bg-zinc-850 rounded-lg text-white font-mono text-[8px] tracking-widest uppercase border border-white/5 transition-all">
                          Ingest & Decompose
                        </button>
                      </div>

                    </div>
                  </motion.div>
                )}

                {activeStep === 2 && (
                  <motion.div
                    key="step2"
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    transition={{ duration: 0.4 }}
                    className="relative w-full h-full flex items-center justify-center p-4"
                  >
                    {/* Animated Analytics Dashboard Screen from Image 1 */}
                    <div className="w-[380px] sm:w-[420px] bg-zinc-950/95 border border-white/10 rounded-2xl p-5 shadow-[0_20px_50px_rgba(0,0,0,0.9)] flex flex-col justify-between text-left relative overflow-hidden">
                      <div className="absolute top-0 right-0 w-24 h-24 bg-electric-500/5 rounded-full blur-2xl" />
                      
                      {/* Top Header Grid */}
                      <div className="flex justify-between items-center pb-3 border-b border-white/5">
                        <div className="flex items-center space-x-2">
                          <div className="relative w-5 h-5 rounded-md bg-white/5 border border-white/10 flex items-center justify-center">
                            <div className="w-2 h-2 rounded bg-electric-400 animate-pulse" />
                          </div>
                          <span className="text-[10px] font-mono text-zinc-400 leading-none">Agent Pipeline</span>
                        </div>
                        <span className="text-[8px] font-mono text-zinc-400 select-all bg-electric-950/40 px-2 py-0.5 rounded border border-electric-500/30">VERDICT: MANIPULATED</span>
                      </div>

                      {/* Big metric reading identical to image 1 */}
                      <div className="py-4 flex justify-between items-start gap-4">
                        <div>
                          <span className="text-[8px] lowercase text-zinc-500 tracking-wider font-mono block">fusionConfidence</span>
                          <div className="flex items-baseline space-x-1.5 mt-0.5">
                            <span className="text-white font-mono text-xl sm:text-2xl font-bold font-mono">0.87</span>
                            <span className="text-[9px] text-zinc-500 font-mono">±0.04</span>
                          </div>
                          <div className="flex items-center space-x-1 mt-1 text-[8px] text-electric-400 font-mono">
                            <span>✦</span>
                            <span>Facial + Audio agents flagged anomalies</span>
                          </div>
                        </div>

                        {/* Interactive floating state boxes */}
                        <div className="flex gap-2">
                          <div className="bg-zinc-900 border border-white/5 rounded-xl p-3 flex flex-col justify-between w-[95px] h-[75px]">
                            <span className="text-[7px] text-zinc-500 uppercase tracking-widest font-mono">GradCAM</span>
                            <div className="w-6 h-3 rounded-full bg-zinc-800 p-0.5 flex justify-end">
                              <div className="w-2 h-2 rounded-full bg-white animate-pulse" />
                            </div>
                          </div>
                          <div className="bg-zinc-900 border border-white/5 rounded-xl p-3 flex flex-col justify-between w-[95px] h-[75px]">
                            <span className="text-[7px] text-zinc-500 uppercase tracking-widest font-mono">Agent 4/5</span>
                            <span className="text-[10px] font-mono text-electric-400 font-bold block animate-pulse">Running...</span>
                          </div>
                        </div>
                      </div>

                      {/* Small visual line graphs simulating analytical residuals */}
                      <div className="h-16 bg-zinc-900/60 border border-white/5 rounded-xl p-2.5 flex flex-col justify-between">
                        <div className="flex justify-between items-center text-[8px] text-zinc-500 font-mono">
                          <span>Agent score distribution</span>
                          <span>Fusion weights</span>
                        </div>
                        <div className="grid grid-cols-12 gap-0.5 items-end h-7 max-w-[240px] pt-1">
                          <div className="h-[20%] bg-zinc-800 rounded-sm" />
                          <div className="h-[30%] bg-zinc-800 rounded-sm" />
                          <div className="h-[50%] bg-zinc-800 rounded-sm" />
                          <div className="h-[40%] bg-zinc-800 rounded-sm" />
                          <div className="h-[70%] bg-zinc-800 rounded-sm" />
                          <div className="h-[60%] bg-electric-500/50 rounded-sm" />
                          <div className="h-[80%] bg-electric-500/75 rounded-sm" />
                          <div className="h-[95%] bg-electric-400 rounded-sm animate-pulse" />
                          <div className="h-[75%] bg-electric-500 rounded-sm" />
                          <div className="h-[60%] bg-electric-500/60 rounded-sm" />
                          <div className="h-[45%] bg-zinc-800 rounded-sm" />
                          <div className="h-[30%] bg-zinc-800 rounded-sm" />
                        </div>
                      </div>
                    </div>
                  </motion.div>
                )}

                {activeStep === 3 && (
                  <motion.div
                    key="step3"
                    initial={{ opacity: 0, scale: 0.95 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={{ opacity: 0, scale: 0.95 }}
                    transition={{ duration: 0.4 }}
                    className="relative w-full h-full flex items-center justify-center p-4"
                  >
                    {/* Beautiful smartphone mockup in "Public Sense" style displaying verification & biometric certificates */}
                    <div className="w-[170px] sm:w-[185px] h-[270px] sm:h-[300px] bg-black border border-white/10 rounded-[36px] p-3.5 shadow-2xl relative overflow-hidden flex flex-col justify-between text-[11px] font-sans border-t-[5px] border-t-zinc-900 border-b-[5px] border-b-zinc-900 text-left">
                      
                      {/* Top micro bezel and stats */}
                      <div className="flex justify-between items-center text-[7px] text-zinc-500 font-mono pb-2 border-b border-zinc-900/50">
                        <span>09:41 SECURE</span>
                        <div className="w-12 h-2.5 bg-zinc-950 border border-white/5 rounded-full" />
                        <div className="flex gap-0.5">
                          <span className="w-1.5 h-1 bg-electric-500 rounded-xs animate-pulse" />
                          <span className="w-1.5 h-1 bg-electric-600 rounded-xs" />
                        </div>
                      </div>

                      {/* Simple neat auditor/cooperation profile card */}
                      <div className="my-2 p-2 bg-zinc-950/85 border border-electric-500/10 rounded-xl">
                        <div className="flex items-center space-x-1.5">
                          <div className="w-5 h-5 rounded-full bg-electric-950 border border-electric-500/30 flex items-center justify-center text-[7px] text-electric-400 font-bold uppercase select-none">
                            BA
                          </div>
                          <div className="min-w-0">
                            <p className="text-[8px] text-zinc-100 font-semibold leading-none truncate">DeepTrace AI</p>
                            <p className="text-[6px] text-zinc-500 leading-none tracking-widest uppercase mt-0.5 truncate flex-shrink-0">Forensic Report</p>
                          </div>
                        </div>
                      </div>

                      {/* Interactive account balance details */}
                      <div className="space-y-1">
                        <span className="text-[6px] text-zinc-550 uppercase tracking-widest font-mono block">VERDICT</span>
                        <p className="text-sm font-bold tracking-wide text-white">87% MANIPULATED</p>
                        
                        {/* Green profit badge path */}
                        <div className="inline-flex items-center px-1.5 py-0.5 rounded-full bg-electric-950 border border-electric-900/60 text-[6px] text-electric-400 font-mono">
                          <span>REPORT EN + BN READY</span>
                        </div>
                      </div>

                      {/* Chart preview in smartphone container */}
                      <div className="h-10 bg-zinc-950 rounded-lg p-1.5 border border-zinc-900 flex items-end">
                        <svg className="w-full h-full text-electric-400" viewBox="0 0 100 30" fill="none" preserveAspectRatio="none">
                          <path d="M0,25 Q15,4 30,22 T60,6 T90,18 L100,20 L100,30 L0,30 Z" fill="rgba(0, 209, 255, 0.05)" />
                          <path d="M0,25 Q15,4 30,22 T60,6 T90,18 L100,20 animate-pulse" stroke="currentColor" strokeWidth="1" strokeLinecap="round" />
                        </svg>
                      </div>

                      {/* Small interaction button */}
                      <button className="w-full py-1.5 bg-zinc-900 hover:bg-electric-950 text-white hover:text-electric-400 border border-white/5 text-[7px] uppercase font-mono tracking-widest rounded-lg transition-all text-center">
                        Verify Docket
                      </button>

                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

          </div>

          {/* Staggered Navigation Step Switcher: STEP 1 | [ STEP 2 ] | STEP 3 */}
          <div className="max-w-2xl mx-auto pt-10 pb-8 flex flex-col items-center">
            
            {/* Elegant Horizontal Step Buttons Line */}
            <div className="flex items-center space-x-1 sm:space-x-4 border-b border-white/5 pb-2 w-full justify-between sm:justify-center font-mono text-[10px] sm:text-xs">
              
              <button 
                onClick={() => setActiveStep(1)}
                className={`py-2 px-4 transition-all duration-300 uppercase tracking-widest cursor-pointer ${
                  activeStep === 1 
                    ? "text-electric-400 font-bold border-b-2 border-electric-500 scale-102"
                    : "text-zinc-500 hover:text-zinc-300 font-normal"
                }`}
              >
                Step 1
              </button>

              <span className="text-zinc-700 hidden sm:inline select-none">/</span>

              <button 
                onClick={() => setActiveStep(2)}
                className={`py-2 px-4 transition-all duration-300 uppercase tracking-widest cursor-pointer ${
                  activeStep === 2 
                    ? "text-electric-400 font-bold border-b-2 border-electric-500 scale-102"
                    : "text-zinc-500 hover:text-zinc-300 font-normal"
                }`}
              >
                [ Step 2 ]
              </button>

              <span className="text-zinc-700 hidden sm:inline select-none">/</span>

              <button 
                onClick={() => setActiveStep(3)}
                className={`py-2 px-4 transition-all duration-300 uppercase tracking-widest cursor-pointer ${
                  activeStep === 3 
                    ? "text-electric-400 font-bold border-b-2 border-electric-500 scale-102"
                    : "text-zinc-500 hover:text-zinc-300 font-normal"
                }`}
              >
                Step 3
              </button>

            </div>

            {/* Content box representing active step description text */}
            <div className="text-center pt-8 max-w-xl mx-auto space-y-3 px-4 sm:px-0">
              <AnimatePresence mode="wait">
                {activeStep === 1 && (
                  <motion.div
                    key="desc1"
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -5 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-2"
                  >
                    <h4 className="font-sans font-bold text-base text-white">Step 1: Media Ingestion</h4>
                    <p className="text-zinc-400 text-xs leading-relaxed font-light">
                      Upload image or video via the frontend. FastAPI validates type and size, generates a UUID scan_id, and the preprocessor extracts frames, crops faces, separates audio, and runs OCR — preparing media for all five forensic agents.
                    </p>
                  </motion.div>
                )}

                {activeStep === 2 && (
                  <motion.div
                    key="desc2"
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -5 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-2"
                  >
                    <h4 className="font-sans font-bold text-base text-white">Step 2: Five Agents & Fusion</h4>
                    <p className="text-zinc-400 text-xs leading-relaxed font-light">
                      Celery dispatches all five agents simultaneously. Each returns a score and evidence JSON. The cross-attention fusion engine applies weighted combination, Platt scaling, and outputs a calibrated verdict — MANIPULATED, AUTHENTIC, or UNCERTAIN — with uncertainty range.
                    </p>
                  </motion.div>
                )}

                {activeStep === 3 && (
                  <motion.div
                    key="desc3"
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -5 }}
                    transition={{ duration: 0.3 }}
                    className="space-y-2"
                  >
                    <h4 className="font-sans font-bold text-base text-white">Step 3: Forensic Report</h4>
                    <p className="text-zinc-400 text-xs leading-relaxed font-light">
                      The LLM receives structured evidence JSON — never raw media — and generates a four-section forensic report in English and Bangla. GradCAM produces a suspicion heatmap. Results include agent scores, confidence gauge, timeline, and downloadable PDF.
                    </p>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

          </div>

        </section>


        {/* Deeper Exploration Section: How DeepTrace Proves Fakes */}
        <section id="vectors-section" className="py-24 bg-zinc-950/20 border-b border-zinc-900/60 relative px-4 sm:px-6 lg:px-8">
          <div className="max-w-7xl mx-auto">
            
            <div className="text-center max-w-3xl mx-auto mb-16 space-y-4">
              <span className="font-mono text-xs text-electric-400 tracking-widest uppercase font-bold block">FIVE FORENSIC AGENTS</span>
              <h2 className="font-display font-extrabold text-3xl sm:text-5xl tracking-tight text-white">
                Multi-Agent Forensic Investigation
              </h2>
              <p className="text-zinc-400 text-sm sm:text-base">
                Five specialized AI agents examine different forensic dimensions in parallel — facial geometry, lighting physics, temporal consistency, audio-visual sync, and semantic context — before cross-attention fusion combines the evidence.
              </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
              
              {/* Left Side: Diagnostics Sidebar Tabs */}
              <div className="lg:col-span-5 space-y-3">
                {EXPLAINER_VECTORS.map((vector, i) => {
                  const isActive = activeVectorIndex === i;
                  return (
                    <button
                      key={i}
                      onClick={() => setActiveVectorIndex(i)}
                      className={`w-full p-4 rounded-lg text-left transition-all duration-200 border flex items-start space-x-4 cursor-pointer outline-none ${
                        isActive
                          ? "bg-zinc-950 border-electric-500/30 shadow-lg"
                          : "bg-transparent border-transparent hover:bg-zinc-955/30 hover:border-zinc-900"
                      }`}
                    >
                      <div className={`p-2.5 rounded-lg shrink-0 ${
                        isActive ? "bg-electric-950 text-electric-400 border border-electric-900/50" : "bg-zinc-950 text-zinc-500 border border-zinc-900/40"
                      }`}>
                        {i === 0 && <Fingerprint className="w-5 h-5" />}
                        {i === 1 && <Cpu className="w-5 h-5" />}
                        {i === 2 && <Eye className="w-5 h-5" />}
                        {i === 3 && <Volume2 className="w-5 h-5" />}
                        {i === 4 && <Info className="w-5 h-5" />}
                      </div>
                      <div className="space-y-1">
                        <h4 className={`font-display font-bold text-sm sm:text-base ${isActive ? "text-white" : "text-zinc-400"}`}>
                          {vector.title}
                        </h4>
                        <p className="text-xs text-zinc-500 line-clamp-1">{vector.tagline}</p>
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Right Side: Active Tab Detail Card */}
              <div className="lg:col-span-7 bg-zinc-955 border border-zinc-900 rounded-xl p-6 sm:p-8 relative min-h-[350px] flex flex-col justify-between">
                <div className="absolute top-0 right-0 w-48 h-48 bg-electric-500/5 rounded-full blur-3xl pointer-events-none" />

                <div className="space-y-6">
                  
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-zinc-900 gap-3">
                    <div>
                      <span className="text-[10px] font-mono text-zinc-500 uppercase tracking-widest block font-bold leading-none mb-1">
                        ACTIVE FORENSIC AGENT
                      </span>
                      <h3 className="font-display font-extrabold text-xl text-white">
                        {EXPLAINER_VECTORS[activeVectorIndex].title}
                      </h3>
                    </div>
                    <span className="shrink-0 inline-block px-3 py-1 bg-electric-950 text-electric-400 border border-electric-900 text-xs font-mono rounded">
                      AGENT_0{activeVectorIndex + 1}
                    </span>
                  </div>

                  <p className="text-sm sm:text-base text-zinc-350 leading-relaxed">
                    {EXPLAINER_VECTORS[activeVectorIndex].explainHow}
                  </p>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-4">
                    <div className="p-3.5 bg-black rounded border border-zinc-900">
                      <span className="text-[10px] font-mono text-zinc-500 uppercase block font-bold mb-1">EVIDENCE TYPE</span>
                      <span className="text-xs text-white font-medium">{EXPLAINER_VECTORS[activeVectorIndex].proofType}</span>
                    </div>
                    <div className="p-3.5 bg-black rounded border border-zinc-900">
                      <span className="text-[10px] font-mono text-zinc-500 uppercase block font-bold mb-1">FORENSIC STANDARD</span>
                      <span className="text-xs text-electric-400 font-medium font-mono">{EXPLAINER_VECTORS[activeVectorIndex].legalStandard}</span>
                    </div>
                  </div>

                </div>

                <div className="pt-6 mt-8 border-t border-white/5 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs">
                  <span className="font-mono text-zinc-500">
                    * LLM isolated from classification — cannot hallucinate findings the pipeline did not compute.
                  </span>
                  <button
                    onClick={() => {
                      triggerToast("BLUEPRINT_DOWNLOAD: DeepTrace AI Complete Project Blueprint (BuildFest 2026 v1.0) prepared and transmitted.");
                    }} 
                    className="flex items-center space-x-1.5 text-white hover:text-zinc-300 font-mono font-bold transition-all text-xs cursor-pointer outline-none"
                  >
                    <span>Read Whitepaper</span>
                    <ExternalLink className="w-3.5 h-3.5 text-zinc-500" />
                  </button>
                </div>

              </div>

            </div>

          </div>
        </section>


        {/* Action / Use Case Audiences */}
        <section id="audience-section" className="py-24 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 border-b border-zinc-900/60">
          
          <div className="text-center max-w-3xl mx-auto mb-16 space-y-4">
            <span className="font-mono text-xs text-electric-400 tracking-widest uppercase font-bold block">TARGET USERS</span>
            <h2 className="font-display font-extrabold text-3xl sm:text-5xl tracking-tight text-white">
              Who Needs Explainable Deepfake Forensics?
            </h2>
            <p className="text-zinc-400 text-sm sm:text-base">
              A system that says "82% fake" with no evidence cannot be acted on by journalists, lawyers, banks, or election monitors. DeepTrace produces forensic-grade output for every consequential decision-maker.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            
            {/* Journalist Box - Flies from Left */}
            <motion.div 
              initial={{ opacity: 0, x: -70 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: false, amount: 0.1 }}
              transition={{ type: "tween", ease: "easeOut", duration: 0.6, delay: 0.1 }}
              className="bg-zinc-950 border border-zinc-900/80 rounded-xl p-6 sm:p-8 flex flex-col justify-between hover:border-electric-500/20 transition-all duration-300 min-h-[340px]"
            >
              <div className="space-y-4">
                <div className="w-10 h-10 rounded-lg bg-electric-950/40 border border-electric-900/60 flex items-center justify-center text-electric-400 mb-2">
                  <Newspaper className="w-5 h-5" />
                </div>
                <h3 className="font-display font-bold text-xl text-white">Journalists & Fact-Checkers</h3>
                <p className="text-zinc-400 text-sm leading-relaxed">
                  Verify viral content before publishing. Bangladesh's 45M+ Facebook users consume news through compressed WhatsApp and Facebook forwards — DeepTrace handles compressed social media media and delivers explainable reports within 30 seconds for breaking stories.
                </p>
              </div>
              <div className="pt-6 mt-8 border-t border-zinc-900 flex items-center justify-between text-xs font-mono">
                <span className="text-zinc-500">WHATSAPP_FB_OPTIMIZED</span>
                <span className="text-electric-400 font-semibold flex items-center space-x-1">
                  <span>Fact-Bundle</span>
                  <ChevronRight className="w-3.5 h-3.5" />
                </span>
              </div>
            </motion.div>

            {/* Banker Box - Flies from Below */}
            <motion.div 
              initial={{ opacity: 0, y: 70 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: false, amount: 0.1 }}
              transition={{ type: "tween", ease: "easeOut", duration: 0.6, delay: 0.2 }}
              className="bg-zinc-950 border border-zinc-900/80 rounded-xl p-6 sm:p-8 flex flex-col justify-between hover:border-electric-500/20 transition-all duration-300 min-h-[340px]"
            >
              <div className="space-y-4">
                <div className="w-10 h-10 rounded-lg bg-electric-950/40 border border-electric-900/60 flex items-center justify-center text-electric-400 mb-2">
                  <Briefcase className="w-5 h-5" />
                </div>
                <h3 className="font-display font-bold text-xl text-white">Fintech & KYC Platforms</h3>
                <p className="text-zinc-400 text-sm leading-relaxed">
                  Defeat deepfake fraud in video verification and KYC flows. Deepfake fraud caused $25M+ in verified financial losses globally in 2024. DeepTrace's audio-visual sync agent verifies phoneme-level lip alignment — the strongest indicator in voice-clone authorization fraud.
                </p>
              </div>
              <div className="pt-6 mt-8 border-t border-zinc-900 flex items-center justify-between text-xs font-mono">
                <span className="text-zinc-500">KYC_FRAUD_DEFENSE</span>
                <span className="text-electric-400 font-semibold flex items-center space-x-1">
                  <span>Audit Logs</span>
                  <ChevronRight className="w-3.5 h-3.5" />
                </span>
              </div>
            </motion.div>

            {/* Judge Box - Flies from Right */}
            <motion.div 
              initial={{ opacity: 0, x: 70 }}
              whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: false, amount: 0.1 }}
              transition={{ type: "tween", ease: "easeOut", duration: 0.6, delay: 0.3 }}
              className="bg-zinc-950 border border-zinc-900/80 rounded-xl p-6 sm:p-8 flex flex-col justify-between hover:border-electric-500/20 transition-all duration-300 min-h-[340px]"
            >
              <div className="space-y-4">
                <div className="w-10 h-10 rounded-lg bg-electric-950/40 border border-electric-900/60 flex items-center justify-center text-electric-400 mb-2">
                  <Scale className="w-5 h-5" />
                </div>
                <h3 className="font-display font-bold text-xl text-white">Courts & Law Enforcement</h3>
                <p className="text-zinc-400 text-sm leading-relaxed">
                  Assess synthetic audio-visual material with reproducible mathematical proof. DeepTrace dossiers satisfy Daubert standard requirements with agent-by-agent evidence, GradCAM heatmaps, and LLM-generated reports suitable for courtroom discovery and official filing.
                </p>
              </div>
              <div className="pt-6 mt-8 border-t border-zinc-900 flex items-center justify-between text-xs font-mono">
                <span className="text-zinc-500">DAUBERT_COMPLIANT</span>
                <span className="text-electric-400 font-semibold flex items-center space-x-1">
                  <span>Expert Spec</span>
                  <ChevronRight className="w-3.5 h-3.5" />
                </span>
              </div>
            </motion.div>

          </div>
        </section>

        {/* Secure Access Form Drawer Block (Final conversion) */}
        <section className="py-24 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 text-center relative overflow-hidden">
          <div className="absolute top-1/2 left-1/2 transform -translate-x-1/2 -translate-y-1/2 w-[550px] h-[350px] bg-electric-505/10 rounded-full blur-[140px] pointer-events-none" />
          
          <div className="max-w-3xl mx-auto space-y-6 relative z-10">
            <span className="font-mono text-xs text-electric-400 tracking-widest uppercase font-bold block">EARLY ACCESS · BUILDFEST 2026</span>
            <h2 className="font-display font-extrabold text-4xl sm:text-6xl text-white tracking-tight">
              Request Sandbox Credentials
            </h2>
            <p className="text-zinc-400 text-sm sm:text-base leading-relaxed max-w-2xl mx-auto">
              Join fact-checking organizations, fintech platforms, and election monitoring bodies piloting explainable deepfake forensics — with full English and Bangla forensic reports from day one.
            </p>

            <div className="pt-6 max-w-md mx-auto">
              {waitlistSubmitted ? (
                <div className="p-6 bg-zinc-950 rounded-xl border border-electric-500/30 space-y-3">
                  <div className="w-12 h-12 rounded-full bg-electric-950 flex items-center justify-center mx-auto text-electric-400 border border-electric-900/40">
                    <CheckCircle2 className="w-6 h-6" />
                  </div>
                  <h4 className="font-display font-bold text-lg text-white">Sandbox Request Registered</h4>
                  <p className="text-xs text-zinc-400">
                    Your application has been queued for early API sandbox access. Free tier includes 50 scans/month with full EN + BN reports.
                  </p>
                  <p className="text-[11px] font-mono text-zinc-500 select-all">
                    QUEUE_ID: {Math.random().toString(36).substring(2, 9).toUpperCase()}-2026
                  </p>
                </div>
              ) : (
                <form 
                  onSubmit={(e) => {
                    e.preventDefault();
                    if (waitlistEmail.trim() === "") return;
                    setWaitlistSubmitted(true);
                  }}
                  className="space-y-4 bg-zinc-950 p-6 rounded-xl border border-zinc-900 text-left"
                >
                  <div className="space-y-1">
                    <label className="text-[10px] font-mono text-zinc-400 uppercase font-bold">PROFESSIONAL ROLE</label>
                    <select 
                      value={waitlistRole}
                      onChange={(e) => setWaitlistRole(e.target.value)}
                      className="w-full bg-black border border-zinc-800 rounded p-2.5 text-xs text-white focus:outline-none focus:border-electric-500"
                    >
                      <option value="Journalist">Investigative Journalist / Fact-Checking Org</option>
                      <option value="Banker">Fintech / KYC Platform</option>
                      <option value="Judge">Digital Court / Law Enforcement</option>
                      <option value="Researcher">Election Monitoring / NGO</option>
                    </select>
                  </div>

                  <div className="space-y-1">
                    <label className="text-[10px] font-mono text-zinc-400 uppercase font-bold">PROFESSIONAL EMAIL ADDRESS</label>
                    <input 
                      type="email" 
                      required
                      placeholder="e.g. editor@factcheck-bureau.org"
                      value={waitlistEmail}
                      onChange={(e) => setWaitlistEmail(e.target.value)}
                      className="w-full bg-black border border-zinc-800 rounded p-2.5 text-xs text-white placeholder-zinc-600 focus:outline-none focus:border-electric-500"
                    />
                  </div>

                  <button 
                    type="submit"
                    className="w-full py-3 bg-white text-black font-mono font-bold text-xs uppercase tracking-wider rounded transition-all hover:bg-electric-400"
                  >
                    DEPLOY SECURE ENROLLMENT KEY
                  </button>

                  <p className="text-[10px] text-zinc-500 leading-normal text-center pt-2">
                    * Ephemeral processing — all uploaded media deleted within 15 minutes. Zero persistent media storage.
                  </p>
                </form>
              )}
            </div>

          </div>
        </section>

      </main>

      {/* Cybernetic Footer */}
      <footer className="bg-black border-t border-zinc-900/80 py-16 px-4 sm:px-6 lg:px-8 overflow-hidden">
        <motion.div 
          initial={{ opacity: 0, y: 30 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: false, amount: 0.15 }}
          transition={{ type: "tween", ease: "easeOut", duration: 0.7 }}
          className="max-w-7xl mx-auto flex flex-col md:flex-row items-center justify-between gap-6"
        >
          <div className="flex items-center space-x-3">
            <Logo size="sm" showText={false} className="text-white" />
            <div>
              <p className="text-xs font-display font-bold text-white tracking-wider">DEEPTRACE AI · BUILDFEST 2026</p>
              <p className="text-[10px] font-mono text-zinc-500">EXPLAINABLE MULTIMODAL DEEPFAKE FORENSICS SYSTEM</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-center gap-x-6 gap-y-2 text-xs font-mono text-zinc-500">
            <span>EN + BN REPORTS</span>
            <span className="text-zinc-800">•</span>
            <span>5-AGENT PIPELINE</span>
            <span className="text-zinc-800">•</span>
            <span>EPHEMERAL PROCESSING</span>
          </div>

          <p className="text-xs font-mono text-zinc-500">
            © {new Date().getFullYear()} Team 500 Idea Server Error · DeepTrace AI
          </p>
        </motion.div>
      </footer>
      {/* Access Modal Drawer overlay */}
      <AnimatePresence>
        {waitlistModalOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
            
            {/* Modal Backdrop */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setWaitlistModalOpen(false)}
              className="absolute inset-0 bg-black/95 backdrop-blur-sm"
            />

            {/* Modal Content Drawer */}
            <motion.div
              initial={{ opacity: 0, scale: 0.98, y: 12 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.98, y: 12 }}
              className="w-full max-w-md bg-zinc-955 border border-white/10 rounded overflow-hidden p-6 relative z-10 text-left shadow-2xl"
            >
              <div className="flex items-center justify-between pb-4 border-b border-zinc-900">
                <div className="flex items-center space-x-3">
                  <Logo size="sm" showText={false} className="text-white" />
                  <span className="font-sans font-bold text-base text-white uppercase tracking-wider">Secure Access Gate</span>
                </div>
                <button
                  onClick={() => setWaitlistModalOpen(false)}
                  className="p-1.5 rounded hover:bg-zinc-900 text-zinc-500 hover:text-white transition-colors cursor-pointer"
                >
                  <span className="sr-only">Close</span>
                  <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 18L18 6M6 6l12 12" />
                  </svg>
                </button>
              </div>

              <div className="py-4 space-y-4">
                <div className="p-4 bg-zinc-950 rounded border border-white/5 text-xs text-zinc-400 leading-relaxed flex items-start space-x-2.5">
                  <Info className="w-4 h-4 shrink-0 text-white" />
                  <span>Sandbox access requires verification. DeepTrace uses ephemeral processing — all media is deleted within 15 minutes and never stored persistently.</span>
                </div>

                {waitlistSubmitted ? (
                  <div className="p-4 bg-zinc-950 rounded border border-white/5 text-center space-y-3">
                    <CheckCircle2 className="w-8 h-8 text-white mx-auto animate-pulse" />
                    <h4 className="font-sans font-medium text-white text-sm">Application Received Successfully</h4>
                    <p className="text-xs text-zinc-400">Our support engineers will email keys matching your sector credentials.</p>
                  </div>
                ) : (
                  <form 
                    onSubmit={(e) => {
                      e.preventDefault();
                      setWaitlistSubmitted(true);
                    }}
                    className="space-y-4"
                  >
                    <div className="space-y-1">
                      <label className="text-[10px] font-mono text-zinc-400 uppercase block font-bold">Select Active Jurisdiction</label>
                      <select 
                        value={waitlistRole}
                        onChange={(e) => setWaitlistRole(e.target.value)}
                        className="w-full bg-black border border-white/5 rounded p-2 text-xs text-white focus:outline-none focus:border-white/20 select-all"
                      >
                        <option value="Journalist">Investigative Journalist / Fact-Checking Org</option>
                        <option value="Banker">Fintech / KYC Platform</option>
                        <option value="Judge">Digital Court / Law Enforcement</option>
                        <option value="Researcher">Election Monitoring / NGO</option>
                      </select>
                    </div>

                    <div className="space-y-1">
                      <label className="text-[10px] font-mono text-zinc-400 uppercase block font-bold">Professional Email Address</label>
                      <input 
                        type="email" 
                        required
                        placeholder="editor@factcheck-bureau.org"
                        value={waitlistEmail}
                        onChange={(e) => setWaitlistEmail(e.target.value)}
                        className="w-full bg-black border border-white/5 rounded p-2 text-xs text-white focus:outline-none focus:border-white/20"
                      />
                    </div>

                    <div className="pt-2">
                      <button 
                        type="submit"
                        className="w-full py-2.5 bg-white hover:bg-zinc-200 text-black font-mono font-bold text-xs uppercase tracking-wider rounded transition-all cursor-pointer"
                      >
                        Submit Secure Request
                      </button>
                    </div>
                  </form>
                )}
              </div>

              <div className="pt-3 border-t border-zinc-900 text-[10px] font-mono text-zinc-500 text-center">
                PORTAL IDENTIFIER: DT-GATE-3000
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* Luxury Minimalist Toast Notification */}
      <AnimatePresence>
        {activeToast && (
          <motion.div
            initial={{ opacity: 0, y: 30, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 15, scale: 0.98 }}
            transition={{ duration: 0.25, ease: "easeOut" }}
            className="fixed bottom-6 right-6 z-[100] max-w-sm w-full bg-zinc-955 border border-white/10 p-4 rounded shadow-[0_12px_40px_rgba(0,0,0,0.65)] flex items-start gap-3.5"
          >
            <div className="w-7 h-7 rounded bg-white/5 border border-white/10 flex items-center justify-center shrink-0">
              <Download className="w-3.5 h-3.5 text-white" />
            </div>
            <div className="flex-1 space-y-1">
              <p className="text-[10px] font-mono font-bold uppercase tracking-[0.2em] text-white">SYSTEM TRANSMISSION</p>
              <p className="text-[11px] text-zinc-400 leading-relaxed font-mono">{activeToast}</p>
            </div>
          </motion.div>
        )}
      </AnimatePresence>



    </div>
  );
}