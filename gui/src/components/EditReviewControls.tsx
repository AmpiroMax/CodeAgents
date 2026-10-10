import { useContext } from "react";
import { EditReviewContext } from "../hooks/useEditReview";
import "./devux.css";

/**
 * Accept / Reject on an ``edit_file`` diff card. Reject reverts the file;
 * when it changed since the edit the server says why it can't, shown here.
 * Renders nothing outside an ``EditReviewContext`` or for unknown edits.
 */
export function EditReviewControls({ editId }: { editId: string | undefined }) {
  const review = useContext(EditReviewContext);
  if (!review || !editId) return null;
  const info = review.statuses[editId];
  const error = review.errors[editId];
  const busy = review.busy.has(editId);
  if (!info || info.status === "unknown") {
    return error ? <div className="edit-review-error">{error}</div> : null;
  }
  if (info.status === "accepted") {
    return <span className="edit-review-state accepted">accepted</span>;
  }
  if (info.status === "rejected") {
    return <span className="edit-review-state rejected">rejected · reverted</span>;
  }
  return (
    <div className="edit-review">
      <div className="edit-review-buttons">
        <button
          disabled={busy}
          onClick={() => review.decide(editId, "reject")}
          title="Undo this edit (only while the file hasn't changed since)"
          type="button"
        >
          Reject
        </button>
        <button
          className="primary"
          disabled={busy}
          onClick={() => review.decide(editId, "accept")}
          title="Keep this edit"
          type="button"
        >
          Accept
        </button>
      </div>
      {error ? <div className="edit-review-error">{error}</div> : null}
    </div>
  );
}
