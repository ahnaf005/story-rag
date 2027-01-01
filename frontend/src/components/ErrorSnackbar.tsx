"use client";

import Alert from "@mui/material/Alert";
import Snackbar from "@mui/material/Snackbar";

interface Props {
  message: string | null;
  onClose: () => void;
}

export default function ErrorSnackbar({ message, onClose }: Props) {
  return (
    <Snackbar
      open={message !== null}
      autoHideDuration={8000}
      onClose={(_, reason) => reason !== "clickaway" && onClose()}
      anchorOrigin={{ vertical: "top", horizontal: "center" }}
    >
      <Alert severity="error" variant="filled" onClose={onClose}>
        {message}
      </Alert>
    </Snackbar>
  );
}
