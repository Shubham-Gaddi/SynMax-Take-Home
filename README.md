
- **SynMax Take Home Assignment**
  - OPENAI API KEY

  Place your OpenAI API key in the environment variable `OPENAI_API_KEY` or in a `.env` file at the repository root. Example (Windows `cmd.exe`):

  ```cmd
  set OPENAI_API_KEY=sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXX
  ```

  DATASET LOCATION

  Place your dataset file in the `data_storage/` directory. The program expects a Parquet file named `pipeline_data.parquet` by default. Example path:

  ```
  data_storage/pipeline_data.parquet
  ```

  REQUIREMENTS

  Install the packages listed in `requirements.txt`:

  ```cmd
  python -m pip install -r requirements.txt
  ```

  HOW TO RUN

  Activate your virtual environment and run the main script:

  ```cmd
  .\.venv\Scripts\activate
  D:\Workspaces\DATAGEN-v2\.venv\Scripts\python.exe main.py
  ```
