// The "Three different numbers" panel: the 92.1 % from the one-time sealed grape-only check must be labelled as a historical, 3-of-36-class result and
// must never sit in the sentence that describes the served system's accuracy.
import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { AccuracyNotions, splitSealedSentence } from "../components/AnalysisPanels.jsx";

const SEALED = "On the sealed locked test (3 of 36 classes had enough independent images to be evaluated: all grape) pooled accuracy was 92.1% (95% CI 91.0-93.1%); the other 33 classes could not be evaluated.";
const HEADLINE = `Served rule (ViT-B/16 + MobileNetV2 fusion with centre-crop views): on 2,263 real-world development photographs 80.25% correct (ViT-B/16 alone 76.5%); this set influenced development and is not independent. ${SEALED} 16.1% of development photographs reach CONFIRMED; 98.4% of those were correct.`;
const ctx = (headline) => ({
  model_evaluation_accuracy: [{ model: "ViT-B/16", value: 0.7649, n_images: 2263, split: "real-world development test set (not independent: it influenced development)", meaning: "m" }],
  external_field_evaluation: { available: true, headline },
});

describe("AccuracyNotions sealed-set sentence", () => {
  it("splits the sealed sentence out of the headline", () => {
    const { main, sealed } = splitSealedSentence(HEADLINE);
    expect(sealed).toBe(SEALED);
    expect(main).not.toMatch(/92\.1/);
    expect(main).toMatch(/80\.25% correct/);
    expect(main).toMatch(/98\.4% of those were correct/);
  });

  it("leaves a headline without that sentence untouched", () => {
    expect(splitSealedSentence("plain headline")).toEqual({ main: "plain headline", sealed: null });
    expect(splitSealedSentence(null)).toEqual({ main: null, sealed: null });
  });

  it("shows 92.1 % only inside a box labelled historical, grape-only and not overall accuracy", () => {
    render(<AccuracyNotions ctx={ctx(HEADLINE)} imageConfidence={0.95} />);
    const panel = screen.getByTestId("accuracy-notions");
    const box = within(panel).getByTestId("historical-sealed-result");
    expect(box).toHaveTextContent(/Historical result/);
    expect(box).toHaveTextContent(/grape only \(3 of 36 classes\)/);
    expect(box).toHaveTextContent(/Not Plantify's overall accuracy/);
    expect(box).toHaveTextContent(/92\.1%/);
    // everywhere else in the panel the number must not appear
    const outside = Array.from(panel.querySelectorAll("p, li, h2, h3")).filter((el) => !box.contains(el)).map((el) => el.textContent).join(" ");
    expect(outside).not.toMatch(/92\.1/);
    expect(outside).toMatch(/80\.25% correct/);
  });

  it("shows no historical box when the headline has no sealed sentence", () => {
    render(<AccuracyNotions ctx={ctx("Development photographs only.")} imageConfidence={0.5} />);
    expect(screen.queryByTestId("historical-sealed-result")).toBeNull();
  });
});
