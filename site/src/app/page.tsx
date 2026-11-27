import { SceneCanvas } from "@/canvas/SceneCanvas";
import { NarrativeStage } from "@/components/sections/NarrativeStage";

export default function LandingPage() {
  return (
    <main className="relative min-h-dvh bg-black">
      <SceneCanvas />
      <NarrativeStage />
    </main>
  );
}
