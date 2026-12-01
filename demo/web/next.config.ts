import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // Static HTML/JS/CSS in out/: no server, no API routes.
  output: "export",
  images: { unoptimized: true },
};

export default nextConfig;
