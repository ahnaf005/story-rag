"use client";

import UploadFileIcon from "@mui/icons-material/UploadFile";
import Button from "@mui/material/Button";
import LinearProgress from "@mui/material/LinearProgress";
import Paper from "@mui/material/Paper";
import Stack from "@mui/material/Stack";
import Typography from "@mui/material/Typography";
import { useState, type DragEvent } from "react";
import { errorMessage, MAX_UPLOAD_MB, uploadDocument } from "@/lib/api";

const ACCEPT = ".txt,.doc,.docx,.pdf";

interface Upload {
  id: number;
  name: string;
  percent: number;
  state: "sending" | "sent" | "failed";
  message?: string;
}

let nextId = 0;

export default function UploadArea({ onUploaded }: { onUploaded: () => void }) {
  const [uploads, setUploads] = useState<Upload[]>([]);
  const [dragging, setDragging] = useState(false);

  function update(id: number, change: Partial<Upload>) {
    setUploads((all) => all.map((item) => (item.id === id ? { ...item, ...change } : item)));
  }

  async function send(id: number, file: File) {
    try {
      if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
        throw new Error(`This file is larger than ${MAX_UPLOAD_MB} MB.`);
      }
      await uploadDocument(file, (percent) => update(id, { percent }));
      update(id, { state: "sent" });
      onUploaded();
    } catch (e) {
      update(id, { state: "failed", message: errorMessage(e) });
    }
  }

  function add(files: FileList | null) {
    const added = Array.from(files ?? [], (file) => ({ id: nextId++, file }));
    // Finished rows make way for the new ones.
    setUploads((all) => [
      ...all.filter((item) => item.state === "sending"),
      ...added.map(({ id, file }) => ({
        id,
        name: file.name,
        percent: 0,
        state: "sending" as const,
      })),
    ]);
    for (const { id, file } of added) void send(id, file);
  }

  function onDrop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    add(event.dataTransfer.files);
  }

  return (
    <Paper
      variant="outlined"
      onDragOver={(event) => {
        event.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      sx={{
        p: 3,
        borderStyle: "dashed",
        borderColor: dragging ? "primary.main" : undefined,
        bgcolor: dragging ? "action.hover" : undefined,
      }}
    >
      <Stack spacing={1} sx={{ alignItems: "center", textAlign: "center" }}>
        <Typography>Drop files here, or</Typography>
        <Button component="label" variant="contained" startIcon={<UploadFileIcon />}>
          Choose files
          <input
            type="file"
            multiple
            accept={ACCEPT}
            style={{ position: "absolute", width: 1, height: 1, opacity: 0 }}
            onChange={(event) => {
              add(event.target.files);
              event.target.value = ""; // so the same file can be chosen again
            }}
          />
        </Button>
        <Typography variant="caption" color="textSecondary">
          Text, Word and text-based PDF files, up to {MAX_UPLOAD_MB} MB each
        </Typography>
      </Stack>
      <Stack spacing={1} sx={{ mt: uploads.length ? 2 : 0 }} aria-live="polite">
        {uploads.map(({ id, name, percent, state, message }) => (
          <div key={id}>
            <Typography
              variant="body2"
              color={state === "failed" ? "error" : undefined}
              sx={{ overflowWrap: "anywhere" }}
            >
              {name}
              {state === "sent" && ": uploaded"}
              {state === "failed" && `: ${message}`}
            </Typography>
            {state === "sending" && (
              <LinearProgress
                variant="determinate"
                value={percent}
                aria-label={`Uploading ${name}`}
              />
            )}
          </div>
        ))}
      </Stack>
    </Paper>
  );
}
