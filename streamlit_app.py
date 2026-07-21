import requests
import streamlit as st

DEFAULT_REGULATION = (
    "All external public communications, social media updates, or technical publications "
    "regarding active company projects must receive explicit, documented pre-approval "
    "from the PR Compliance Committee prior to publication."
)

st.set_page_config(page_title="Compliance Auditor", page_icon="🛡️")
st.title("Compliance Auditor")
st.caption("Check whether a company policy conflicts with a new regulation.")

if "audit_data" not in st.session_state:
    st.session_state.audit_data = None

if "human_review" not in st.session_state:
    st.session_state.human_review = None

regulation = st.text_area("New regulation", value=DEFAULT_REGULATION, height=140)

if st.button("Run compliance check"):
    with st.spinner("Running the policy audit..."):
        try:
            response = requests.post(
                "http://127.0.0.1:5000/audit",
                json={"regulation": regulation},
                timeout=60,
            )
            if response.ok:
                st.session_state.audit_data = response.json()
                st.session_state.human_review = None
            else:
                st.error(f"API request failed: {response.text}")
        except requests.exceptions.RequestException as exc:
            st.error(f"Could not reach the Flask API: {exc}")
            st.info("Start the backend with: python app.py")

if st.session_state.audit_data:
    data = st.session_state.audit_data
    st.success("Audit completed")
    st.subheader("Audit result")
    st.write("**Target regulation:**", data.get("target_regulation", "N/A"))
    st.write("**Conflict detected:**", data.get("conflict_detected", False))
    st.write("**Recommended action:**", data.get("recommended_action", "N/A"))
    st.write(
        "**Human review required:**",
        "Yes" if data.get("human_review_required", False) else "No",
    )
    st.write("**Trace ID (LangSmith trace id):**", data.get("trace_id", "N/A"))

    conflicts = data.get("conflicting_policies", [])
    if conflicts:
        st.write("**Conflicting policies:**")
        for conflict in conflicts:
            st.markdown(
                f"- Policy ID: {conflict.get('policy_id', 'unknown')}\n  - Reason: {conflict.get('reason', 'No reason provided')}"
            )
    else:
        st.write("**Conflicting policies:** None")

    if data.get("human_review_required"):
        st.subheader("Human reviewer feedback")

        with st.form("human_review_form"):
            reviewer_name = st.text_input(
                "Reviewer name",
                value=(st.session_state.human_review.get("reviewer_name", "") if st.session_state.human_review else ""),
            )
            review_comments = st.text_area(
                "Review comments",
                value=(st.session_state.human_review.get("review_comments", "") if st.session_state.human_review else ""),
                height=120,
            )
            submit_review = st.form_submit_button("Submit human review")

            if submit_review:
                if not reviewer_name.strip():
                    st.error("Please enter the reviewer's name before submitting the human review.")
                else:
                    st.session_state.human_review = {
                        "reviewer_name": reviewer_name.strip(),
                        "review_comments": review_comments.strip(),
                    }
                    st.success("Human review captured")

        if st.session_state.human_review:
            st.write("**Reviewer:**", st.session_state.human_review["reviewer_name"])
            st.write("**Comments:**", st.session_state.human_review["review_comments"] or "No comments provided.")

    raw_data = dict(data)
    if st.session_state.human_review:
        raw_data["human_review"] = st.session_state.human_review

    with st.expander("Full raw response"):
        st.json(raw_data)

