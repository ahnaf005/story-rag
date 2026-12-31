import Typography from "@mui/material/Typography";
import type { Metadata } from "next";

export const metadata: Metadata = { title: "Documents · Story RAG" };

export default function DocumentsPage() {
  return (
    <>
      <Typography variant="h4" component="h1" gutterBottom>
        Documents
      </Typography>
      <Typography color="text.secondary">Uploading documents is coming soon.</Typography>
    </>
  );
}
