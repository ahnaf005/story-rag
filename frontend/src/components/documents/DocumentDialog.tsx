"use client";

import Alert from "@mui/material/Alert";
import Button from "@mui/material/Button";
import CircularProgress from "@mui/material/CircularProgress";
import Dialog from "@mui/material/Dialog";
import DialogActions from "@mui/material/DialogActions";
import DialogContent from "@mui/material/DialogContent";
import DialogTitle from "@mui/material/DialogTitle";
import Divider from "@mui/material/Divider";
import Stack from "@mui/material/Stack";
import Typography from "@mui/material/Typography";
import Link from "next/link";
import { useEffect, useState } from "react";
import { errorMessage, getDocument, locationOf, type DocumentDetail } from "@/lib/api";

interface Props {
  id: string;
  title: string;
  onClose: () => void;
}

/** Shows one document's text in the sections used for searching. */
export default function DocumentDialog({ id, title, onClose }: Props) {
  const [detail, setDetail] = useState<DocumentDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let current = true;
    getDocument(id).then(
      (loaded) => current && setDetail(loaded),
      (e) => current && setError(errorMessage(e)),
    );
    return () => {
      current = false;
    };
  }, [id]);

  return (
    <Dialog open onClose={onClose} fullWidth maxWidth="md">
      <DialogTitle>{title}</DialogTitle>
      <DialogContent dividers>
        {error && <Alert severity="error">{error}</Alert>}
        {!detail && !error && <CircularProgress aria-label="Loading" />}
        {detail && (
          <Stack spacing={2} divider={<Divider />}>
            <Typography variant="body2" color="textSecondary" sx={{ overflowWrap: "anywhere" }}>
              {detail.filename}
              {detail.page_count !== null && `, ${detail.page_count} pages`}
            </Typography>
            {detail.error && <Alert severity="error">{detail.error}</Alert>}
            {detail.chunks.map((chunk) => (
              <div key={chunk.chunk_index}>
                <Typography variant="overline" component="h3">
                  {chunk.page_start !== null && `Section ${chunk.chunk_index + 1}, `}
                  {locationOf(chunk)}
                  {!chunk.has_embedding && " (not searchable yet)"}
                </Typography>
                <Typography
                  variant="body2"
                  sx={{ whiteSpace: "pre-line", overflowWrap: "anywhere" }}
                >
                  {chunk.text}
                </Typography>
              </div>
            ))}
          </Stack>
        )}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Close</Button>
        <Button
          variant="contained"
          component={Link}
          href={`/?document=${id}`}
          onClick={onClose}
          disabled={detail?.status !== "ready"}
        >
          Ask about this document
        </Button>
      </DialogActions>
    </Dialog>
  );
}
