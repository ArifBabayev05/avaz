import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  experimental: {
    // Call recordings are several MB; the 1 MB default rejects uploads to /api/analyze.
    serverActions: { bodySizeLimit: "100mb" },
  },
};

export default nextConfig;
