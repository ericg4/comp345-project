import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Ink shortcut demo · Shortcut learning in skin lesion classifiers",
  description: "Two 28px CNNs run in your browser: one learned that ink means melanoma.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
