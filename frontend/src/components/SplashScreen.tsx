import { useEffect } from "react";
import { AnimatePresence, motion, useReducedMotion } from "framer-motion";

interface SplashScreenProps {
  visible: boolean;
  onFinish: () => void;
}

export function SplashScreen({ visible, onFinish }: SplashScreenProps) {
  const shouldReduceMotion = useReducedMotion();

  useEffect(() => {
    if (!visible) return;
    if (shouldReduceMotion) {
      onFinish();
      return;
    }
    const timer = window.setTimeout(onFinish, 1150);
    return () => window.clearTimeout(timer);
  }, [visible, shouldReduceMotion, onFinish]);

  return (
    <AnimatePresence>
      {visible && !shouldReduceMotion && (
        <motion.div
          key="spekcerdas-splash"
          initial={{ opacity: 1 }}
          exit={{ opacity: 0, scale: 1.015 }}
          transition={{ duration: 0.38, ease: [0.22, 1, 0.36, 1] }}
          onClick={onFinish}
          className="fixed inset-0 z-[70] flex cursor-pointer flex-col items-center justify-center bg-[#131314] px-6 select-none"
          role="status"
          aria-label="Memuat SpekCerdas AI"
        >
          <div className="relative flex flex-col items-center">
            <motion.div
              initial={{ opacity: 0, scale: 0.72 }}
              animate={{ opacity: 1, scale: 1.05 }}
              transition={{ duration: 0.75, ease: [0.16, 1, 0.3, 1] }}
              className="splash-aura pointer-events-none absolute -top-10 h-44 w-44 rounded-full blur-2xl"
              aria-hidden="true"
            />

            <motion.img
              src="/logo.png"
              alt="Logo SpekCerdas AI"
              initial={{ opacity: 0, scale: 0.84, y: 8 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              transition={{ duration: 0.55, ease: [0.16, 1, 0.3, 1] }}
              className="relative h-20 w-20 object-contain drop-shadow-[0_6px_22px_rgba(59,130,246,0.28)]"
            />

            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.45, delay: 0.18, ease: [0.16, 1, 0.3, 1] }}
              className="relative mt-5 text-center"
            >
              <p className="text-xl font-semibold tracking-tight text-[#E3E3E3]">
                SpekCerdas{" "}
                <span className="brand-greeting-text font-semibold">AI</span>
              </p>
              <p className="mt-1 text-xs text-[#9AA0A6]">
                Konsultasi Gadget, RAG &amp; Estimasi Harga Bekas
              </p>
            </motion.div>

            <div
              className="relative mt-6 h-[2px] w-28 overflow-hidden rounded-full bg-white/[0.08]"
              aria-hidden="true"
            >
              <motion.div
                initial={{ x: "-100%" }}
                animate={{ x: "0%" }}
                transition={{ duration: 0.82, delay: 0.14, ease: [0.22, 1, 0.36, 1] }}
                className="h-full w-full rounded-full bg-gradient-to-r from-[#2DD4BF] via-[#60A5FA] to-[#A78BFA]"
              />
            </div>
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
