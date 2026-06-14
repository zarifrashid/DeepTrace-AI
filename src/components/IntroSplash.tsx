import { useRef, useState, useEffect, useCallback } from "react";
import { motion } from "motion/react";
import introVideo from "../../assets/Heartfelt partner appreciation lines that feel fresh and shareable on a budget for meaningful relati - Pin-876302040003495033.mp4";

interface IntroSplashProps {
  onComplete: () => void;
}

export function IntroSplash({ onComplete }: IntroSplashProps) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [phase, setPhase] = useState<"enter" | "playing" | "exiting">("enter");
  const completedRef = useRef(false);
  const playbackStartedRef = useRef(false);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  const finishIntro = useCallback(() => {
    if (completedRef.current) return;
    completedRef.current = true;
    setPhase("exiting");
    window.setTimeout(() => onCompleteRef.current(), 1000);
  }, []);

  const startPlayback = useCallback(async () => {
    const video = videoRef.current;
    if (!video || completedRef.current || playbackStartedRef.current) return;

    playbackStartedRef.current = true;
    video.currentTime = 0;

    try {
      await video.play();
      setPhase("playing");
    } catch {
      playbackStartedRef.current = false;
      window.setTimeout(async () => {
        if (!videoRef.current || completedRef.current || playbackStartedRef.current) return;
        playbackStartedRef.current = true;
        try {
          await videoRef.current.play();
          setPhase("playing");
        } catch {
          playbackStartedRef.current = false;
        }
      }, 150);
    }
  }, []);

  const handleEnded = useCallback(() => {
    const video = videoRef.current;
    if (!video) return;

    const nearEnd =
      Number.isFinite(video.duration) &&
      video.duration > 0 &&
      video.currentTime >= video.duration - 0.35;

    if (nearEnd || video.ended) {
      finishIntro();
    }
  }, [finishIntro]);

  const handleLoadedData = useCallback(() => {
    startPlayback();
  }, [startPlayback]);

  useEffect(() => {
    // Restore whatever value was previously set (rather than unconditionally
    // clearing it) so this doesn't clobber another component's overflow
    // setting if IntroSplash is ever remounted alongside one.
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, []);

  // Ensure playback starts even if loadeddata already fired before handlers attached
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
      startPlayback();
    }
  }, [startPlayback]);

  return (
    <motion.div
      className="intro-splash fixed inset-0 z-[300] flex items-center justify-center bg-black"
      initial={{ opacity: 1 }}
      animate={
        phase === "exiting"
          ? { opacity: 0, scale: 1.04, filter: "blur(10px)" }
          : { opacity: 1, scale: 1, filter: "blur(0px)" }
      }
      transition={{ duration: 0.95, ease: [0.22, 1, 0.36, 1] }}
      aria-hidden={phase === "exiting"}
    >
      <motion.div
        className="relative w-full h-full flex items-center justify-center"
        initial={{ opacity: 0, scale: 0.97 }}
        animate={
          phase === "enter"
            ? { opacity: 0, scale: 0.97 }
            : phase === "playing"
              ? { opacity: 1, scale: 1 }
              : { opacity: 0.6, scale: 1.02 }
        }
        transition={{ duration: 0.55, ease: "easeOut" }}
      >
        <video
          ref={videoRef}
          src={introVideo}
          autoPlay
          muted
          playsInline
          preload="auto"
          className="w-full h-full object-cover"
          onLoadedData={handleLoadedData}
          onEnded={handleEnded}
        />
      </motion.div>

      <div className="intro-splash-vignette pointer-events-none absolute inset-0" />
    </motion.div>
  );
}
