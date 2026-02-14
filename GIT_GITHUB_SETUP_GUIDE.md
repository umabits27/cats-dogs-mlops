# 🚀 Complete Git & GitHub Setup Guide for MLOps Project

This guide will help you set up Git and GitHub from scratch for your MLOps assignment.

## 📋 Table of Contents
1. [Create GitHub Account](#1-create-github-account)
2. [Install Git on VM](#2-install-git-on-vm)
3. [Configure Git](#3-configure-git)
4. [Create Personal Access Token](#4-create-personal-access-token)
5. [Create GitHub Repository](#5-create-github-repository)
6. [Connect Local to GitHub](#6-connect-local-to-github)
7. [Common Git Workflows](#7-common-git-workflows)

---

## 1. Create GitHub Account

### Steps:
1. **Visit:** https://github.com
2. **Click:** "Sign up" (top right corner)
3. **Enter:**
   - Email address
   - Password (strong password)
   - Username (e.g., `yourname-mlops` or `john-doe-bits`)
4. **Verify email:** Check your inbox and enter verification code
5. **Choose plan:** Select "Free" (sufficient for this project)
6. **Skip surveys:** Click "Skip personalization" (optional)

✅ **Account Created!**

---

## 2. Install Git on VM

### Check if Git is installed:
```bash
git --version
```

### If not installed:

**For Ubuntu/Debian:**
```bash
sudo apt update
sudo apt install git -y
```

**For CentOS/RHEL/Amazon Linux:**
```bash
sudo yum install git -y
```

### Verify installation:
```bash
git --version
# Should show: git version 2.x.x
```

---

## 3. Configure Git

Set your identity (required for commits):

```bash
# Set your name
git config --global user.name "Your Full Name"

# Set your email (use the same email as GitHub)
git config --global user.email "your.email@example.com"

# Verify
git config --list
```

**Example:**
```bash
git config --global user.name "Rajesh Kumar"
git config --global user.email "rajesh.kumar@example.com"
```

### Optional but recommended:
```bash
# Set default branch name to 'main'
git config --global init.defaultBranch main

# Enable colored output
git config --global color.ui auto

# Cache credentials for 24 hours (avoid typing password repeatedly)
git config --global credential.helper 'cache --timeout=86400'
```

---

## 4. Create Personal Access Token

GitHub no longer accepts passwords for Git operations. You need a token.

### Steps:

1. **Login to GitHub** and click your profile picture (top right)

2. **Go to Settings** → **Developer settings** (bottom left)

3. **Click:** "Personal access tokens" → "Tokens (classic)"

4. **Click:** "Generate new token" → "Generate new token (classic)"

5. **Fill in details:**
   - **Note:** "MLOps Project Token" or "BITS Assignment Token"
   - **Expiration:** Select "90 days" (or "No expiration" if allowed)
   
6. **Select scopes** (permissions):
   - ✅ **repo** - Full control of private repositories
   - ✅ **workflow** - Update GitHub Actions workflows
   - ✅ **write:packages** - Upload packages (optional)

7. **Click:** "Generate token" (at bottom)

8. **CRITICAL:** Copy the token immediately!
   - Token looks like: `ghp_xxxxxxxxxxxxxxxxxxxxxxxxxxxx`
   - Save it in a text file - you won't see it again!
   - This is your "password" for Git operations

---

## 5. Create GitHub Repository

### Steps:

1. **Click** "+" icon (top right) → "New repository"

2. **Fill in:**
   - **Repository name:** `cats-dogs-mlops`
   - **Description:** "End-to-end MLOps pipeline for Cats vs Dogs classification - BITS Pilani Assignment"
   - **Visibility:** 
     - Choose "Public" (can share with instructor)
     - Or "Private" (more secure)
   
3. **IMPORTANT - Do NOT check:**
   - ❌ "Add a README file" (we already have one)
   - ❌ "Add .gitignore" (we already have one)
   - ❌ "Choose a license" (optional later)

4. **Click:** "Create repository"

5. **Copy repository URL:**
   - You'll see: `https://github.com/YOUR-USERNAME/cats-dogs-mlops.git`
   - Copy this URL - you'll need it!

---

## 6. Connect Local to GitHub

On your Cloud VM, in your project directory:

```bash
# Navigate to project
cd /path/to/cats-dogs-mlops

# Initialize Git repository
git init

# Add all files
git add .

# Create first commit
git commit -m "Initial commit: MLOps project structure"

# Add remote repository (replace YOUR-USERNAME!)
git remote add origin https://github.com/YOUR-USERNAME/cats-dogs-mlops.git

# Verify remote
git remote -v

# Push to GitHub
git push -u origin main
```

### When prompted for credentials:
- **Username:** Your GitHub username
- **Password:** Paste your **Personal Access Token** (from Step 4)

**Note:** The token is your password! Don't type your actual GitHub password.

---

## 7. Common Git Workflows

### Daily Git Commands:

#### Check what changed:
```bash
git status
```

#### Add files to staging:
```bash
# Add specific file
git add filename.py

# Add all changes
git add .

# Add specific directory
git add src/
```

#### Commit changes:
```bash
git commit -m "Your descriptive message here"
```

**Good commit messages:**
- ✅ "Add data preprocessing pipeline"
- ✅ "Implement SimpleCNN model architecture"
- ✅ "Fix bug in training loop"
- ❌ "update" (too vague)
- ❌ "changes" (not descriptive)

#### Push to GitHub:
```bash
git push
```

#### Pull latest changes:
```bash
git pull
```

#### View commit history:
```bash
git log --oneline
```

---

### Workflow for M1:

```bash
# 1. Initial setup
git init
git remote add origin https://github.com/YOUR-USERNAME/cats-dogs-mlops.git
git add .
git commit -m "Initial project structure"
git push -u origin main

# 2. After downloading data
git add data/raw.dvc data/.gitignore
git commit -m "Add raw data tracking with DVC"
git push

# 3. After preprocessing
git add data/processed.dvc
git commit -m "Add preprocessed data tracking with DVC"
git push

# 4. After training model
git add models/ mlruns/ src/
git commit -m "Add trained model and MLflow experiments"
git push

# 5. Final M1 submission
git add .
git commit -m "Complete M1: Model development and experiment tracking"
git push
```

---

## 🔧 Troubleshooting

### Issue: "fatal: not a git repository"
**Solution:**
```bash
git init
```

### Issue: "fatal: remote origin already exists"
**Solution:**
```bash
git remote remove origin
git remote add origin <your-repo-url>
```

### Issue: Authentication failed
**Solutions:**
1. Make sure you're using your **Personal Access Token**, not your GitHub password
2. Check token hasn't expired
3. Verify token has correct scopes (repo, workflow)
4. Generate new token if needed

### Issue: "failed to push some refs"
**Solution:**
```bash
# Pull first, then push
git pull origin main --allow-unrelated-histories
git push origin main
```

### Issue: Forgot token
**Solution:**
1. Go back to GitHub Settings → Developer Settings → Personal Access Tokens
2. Click "Generate new token"
3. Save the new token

---

## 📝 Git Best Practices

### 1. Commit often
```bash
# Instead of one large commit
git commit -m "Added everything"

# Do multiple small commits
git commit -m "Add data download script"
git commit -m "Add preprocessing pipeline"
git commit -m "Implement CNN model"
```

### 2. Use meaningful commit messages
- Start with verb: "Add", "Fix", "Update", "Remove"
- Be specific about what changed
- Keep under 50 characters for title

### 3. Don't commit large files
- Data files → Use DVC
- Model files → Use DVC or .gitignore
- Videos → Upload separately
- Only commit code and config files

### 4. Use .gitignore
Already created for you! It prevents committing:
- Data directories
- Model files (*.pth, *.pt)
- Python cache (__pycache__)
- Logs
- Virtual environment

---

## 🎯 Quick Reference

### Essential Commands:
```bash
# Status
git status                          # See what changed

# Add & Commit
git add .                          # Stage all changes
git commit -m "message"            # Commit with message

# Push & Pull
git push                           # Upload to GitHub
git pull                           # Download from GitHub

# History
git log --oneline                  # View commits

# Branch
git branch                         # List branches
git checkout -b feature-name       # Create new branch

# Remote
git remote -v                      # View remotes
```

### Credential Storage:
```bash
# Cache for 1 day (recommended)
git config --global credential.helper 'cache --timeout=86400'

# Store permanently (less secure)
git config --global credential.helper store
# Next push will ask once, then remembers
```

---

## ✅ Checklist for M1

After setup, you should have:

- [ ] GitHub account created
- [ ] Git installed on VM
- [ ] Git configured (name and email)
- [ ] Personal access token created and saved
- [ ] GitHub repository created
- [ ] Local repository initialized
- [ ] Remote origin added
- [ ] Initial commit made
- [ ] Code pushed to GitHub
- [ ] Can view code on GitHub web interface

---

## 🆘 Need Help?

### Common Git Resources:
- **GitHub Docs:** https://docs.github.com
- **Git Cheat Sheet:** https://education.github.com/git-cheat-sheet-education.pdf
- **Interactive Tutorial:** https://learngitbranching.js.org/

### For this project:
1. Check `QUICK_START.md`
2. Check `M1_EXECUTION_GUIDE.md`
3. Use the automated script: `bash scripts/setup_m1_with_git.sh`

---

## 📱 Using Git via GitHub Web Interface (Alternative)

If Git CLI is too complex initially:

1. **Create files directly on GitHub:**
   - Go to your repository
   - Click "Add file" → "Upload files"
   - Drag and drop your project files
   - Commit changes

2. **Download to VM:**
   ```bash
   git clone https://github.com/YOUR-USERNAME/cats-dogs-mlops.git
   cd cats-dogs-mlops
   ```

3. **After local changes:**
   ```bash
   git add .
   git commit -m "Update model training"
   git push
   ```

---

**Good luck! 🚀 Git becomes easier with practice.**
