# Production Deployment & Hosting Checklist

Follow this checklist to deploy the Multi-Agent Research Engine and Streamlit dashboard to production services (Railway, Supabase, and Streamlit Cloud).

---

## 🗄️ Step 1: Database Setup (Supabase)
1. [ ] **Create Project**: Sign in to [Supabase](https://supabase.com) and create a new project.
2. [ ] **Run Database Migrations**:
   - Go to the **SQL Editor** tab in the Supabase Sidebar.
   - Click "New Query" and paste the schema definition from [supabase_schema.sql](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/docker/supabase_schema.sql).
   - Click **Run** to execute and initialize the five tables (`runs`, `tasks`, `findings`, `critiques`, `agent_logs`).
3. [ ] **Retrieve Keys**:
   - Navigate to **Project Settings** -> **API**.
   - Copy the **Project URL** (binds to `SUPABASE_URL`).
   - Copy the **service_role API Key** (binds to `SUPABASE_SERVICE_KEY`). *Do NOT use the public `anon` key since the engine needs write/insert permissions.*

---

## 🔌 Step 2: Backend Host Deployment (Railway)
1. [ ] **Link Repository**: Log in to [Railway](https://railway.app) and link your GitHub repository.
2. [ ] **Set Variables**: Navigate to your Railway service **Variables** tab and add:
   - `OPENROUTER_API_KEY`: *Your valid OpenRouter token*
   - `SUPABASE_URL`: *Supabase Project URL*
   - `SUPABASE_SERVICE_KEY`: *Supabase Service Role key*
   - `SERPAPI_API_KEY`: *(Optional) Web search key*
   - `APP_ENV`: `production`
   - `APP_HOST`: `0.0.0.0`
3. [ ] **Deploy**: Railway automatically reads the configuration in `railway.json` and Nixpacks files. It will build and run the FastAPI server, exposing a public URL.
4. [ ] **Verify Uptime**: Check the deployment logs and confirm `/health` returns `{"status":"ok"}`.

---

## 🎨 Step 3: Frontend Dashboard Deployment (Streamlit Cloud)
1. [ ] **Sign in to Streamlit**: Log in to [Streamlit Share](https://share.streamlit.io).
2. [ ] **New App Setup**:
   - Select your repository, branch, and set the entrypoint path to: `app/dashboard/app.py`.
3. [ ] **Bind Secret Values**:
   - Under Streamlit app settings -> **Secrets**, paste your environment configurations:
     ```toml
     OPENROUTER_API_KEY = "your-api-key"
     SUPABASE_URL = "https://your-project.supabase.co"
     SUPABASE_SERVICE_KEY = "your-service-role-key"
     SERPAPI_API_KEY = "your-serpapi-key" # Optional
     APP_HOST = "your-railway-api-url.up.railway.app" # Bind to Railway URL
     APP_PORT = "80" # Default HTTP port
     APP_ENV = "production"
     ```
4. [ ] **Deploy**: Streamlit Cloud builds the environment and loads your dashboard interface.
