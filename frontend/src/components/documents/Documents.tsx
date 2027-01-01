"use client";

import DeleteIcon from "@mui/icons-material/Delete";
import Button from "@mui/material/Button";
import Chip from "@mui/material/Chip";
import CircularProgress from "@mui/material/CircularProgress";
import Dialog from "@mui/material/Dialog";
import DialogActions from "@mui/material/DialogActions";
import DialogContent from "@mui/material/DialogContent";
import DialogContentText from "@mui/material/DialogContentText";
import DialogTitle from "@mui/material/DialogTitle";
import IconButton from "@mui/material/IconButton";
import Link from "@mui/material/Link";
import Stack from "@mui/material/Stack";
import Tooltip from "@mui/material/Tooltip";
import Typography from "@mui/material/Typography";
import { DataGrid, type GridColDef } from "@mui/x-data-grid";
import { Suspense, useCallback, useEffect, useState } from "react";
import DocumentDialog from "@/components/documents/DocumentDialog";
import UploadArea from "@/components/documents/UploadArea";
import ErrorSnackbar from "@/components/ErrorSnackbar";
import {
  deleteDocument,
  errorMessage,
  listDocuments,
  type DocumentInfo,
  type Status,
} from "@/lib/api";

const POLL_MS = 2000;
const STATUS_COLORS = {
  pending: "default",
  processing: "info",
  ready: "success",
  failed: "error",
} as const satisfies Record<Status, string>;

export default function Documents() {
  const [documents, setDocuments] = useState<DocumentInfo[] | null>(null);
  const [opened, setOpened] = useState<DocumentInfo | null>(null);
  const [deleting, setDeleting] = useState<DocumentInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const busy = documents?.some(({ status }) => status === "pending" || status === "processing");

  const refresh = useCallback(
    () =>
      listDocuments().then(setDocuments, (e) => {
        setDocuments((current) => current ?? []);
        setError(errorMessage(e));
      }),
    [],
  );

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(refresh, POLL_MS);
    return () => clearInterval(timer);
  }, [busy, refresh]);

  async function confirmDelete() {
    if (!deleting) return;
    setDeleting(null);
    try {
      await deleteDocument(deleting.id);
    } catch (e) {
      setError(errorMessage(e));
    }
    await refresh();
  }

  const columns: GridColDef<DocumentInfo>[] = [
    {
      field: "title",
      headerName: "Title",
      flex: 1,
      minWidth: 220,
      renderCell: ({ row }) => (
        <Link component="button" underline="hover" onClick={() => setOpened(row)}>
          {row.title}
        </Link>
      ),
    },
    { field: "collection", headerName: "Collection", width: 110 },
    { field: "source_type", headerName: "Type", width: 80 },
    {
      field: "status",
      headerName: "Status",
      width: 120,
      renderCell: ({ row }) => (
        <Tooltip title={row.error ?? ""}>
          <Chip size="small" label={row.status} color={STATUS_COLORS[row.status]} />
        </Tooltip>
      ),
    },
    { field: "chunk_count", headerName: "Chunks", type: "number", width: 90 },
    {
      field: "created_at",
      headerName: "Created",
      type: "dateTime",
      width: 180,
      valueGetter: (value: string) => new Date(value),
    },
    {
      field: "delete",
      headerName: "",
      width: 60,
      sortable: false,
      filterable: false,
      disableColumnMenu: true,
      renderCell: ({ row }) => (
        <IconButton
          size="small"
          aria-label={`Delete ${row.title}`}
          onClick={(event) => {
            event.stopPropagation(); // don't open the document
            setDeleting(row);
          }}
        >
          <DeleteIcon fontSize="small" />
        </IconButton>
      ),
    },
  ];

  return (
    <Stack spacing={3}>
      <Typography variant="h4" component="h1">
        Documents
      </Typography>
      <UploadArea onUploaded={refresh} />
      {/* The wrapper lets the grid scroll sideways on small screens. */}
      <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", minHeight: 300 }}>
        {/* The grid uses random ids, which Next.js doesn't allow in prerendered HTML. */}
        <Suspense fallback={<CircularProgress aria-label="Loading" />}>
          <DataGrid
            rows={documents ?? []}
            columns={columns}
            loading={documents === null}
            onRowClick={({ row }) => setOpened(row)}
            disableRowSelectionOnClick
            pageSizeOptions={[25, 50, 100]}
            initialState={{
              pagination: { paginationModel: { pageSize: 25 } },
              sorting: { sortModel: [{ field: "created_at", sort: "desc" }] },
            }}
            sx={{ "& .MuiDataGrid-row": { cursor: "pointer" } }}
          />
        </Suspense>
      </div>

      {opened && (
        <DocumentDialog id={opened.id} title={opened.title} onClose={() => setOpened(null)} />
      )}
      <Dialog open={deleting !== null} onClose={() => setDeleting(null)}>
        <DialogTitle>Delete this document?</DialogTitle>
        <DialogContent>
          <DialogContentText sx={{ overflowWrap: "anywhere" }}>
            &ldquo;{deleting?.title}&rdquo; will no longer be used in answers. This can&apos;t be
            undone.
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setDeleting(null)}>Cancel</Button>
          <Button color="error" onClick={confirmDelete}>
            Delete
          </Button>
        </DialogActions>
      </Dialog>
      <ErrorSnackbar message={error} onClose={() => setError(null)} />
    </Stack>
  );
}
