DeepTrace AI — Agent 5 corrected files
======================================

Copy these files into your Agent 5 folder:

  agent5_semantic_inspector.py
  build_knowledge_base.py
  smoke_test_agent5.py
  test_agent5_with_caption.py
  requirements_agent5.txt

Run in PowerShell from D:\DeepTrace AI\Agent 5 with .venv311 active:

  python -m pip install -r requirements_agent5.txt
  python build_knowledge_base.py
  python smoke_test_agent5.py
  python test_agent5_with_caption.py

Expected:
- build_knowledge_base.py creates models\knowledge_base.json
- smoke_test_agent5.py returns JSON with "applicable": true
- test_agent5_with_caption.py returns JSON with sub_scores and provenance evidence

Note:
- The first run may load/download large Hugging Face models.
- The Windows symlink warning is normal and not fatal.
- CCAD will be skipped until models\ccad_reference.npz is created.
