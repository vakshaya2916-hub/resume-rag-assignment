# Git Submission Guide

From inside the extracted `resume_rag_assignment` folder:

```cmd
git init
git add .
git commit -m "Complete resume RAG and job matching assignment"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/resume-rag-assignment.git
git push -u origin main
```

If `origin` already exists:

```cmd
git remote set-url origin https://github.com/YOUR_USERNAME/resume-rag-assignment.git
git push -u origin main
```

Verify that GitHub displays `resume_rag.py`, `job_matcher.py`, `data/`, `notebooks/`, `outputs/`, `tests/`, and `demo/resume_rag_natural_screen_recording.mp4`.

Do not commit `.env`, a virtual environment, model caches, or a production `data/chroma_db/` directory. These are already covered by `.gitignore`.
