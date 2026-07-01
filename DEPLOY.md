# GitHub 및 Vercel 배포

## 사전 확인

프로젝트 루트에서 다음 명령을 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe .\_verify_kakao_llm.py
```

## 로컬 OpenAI 키

`.env.example`을 `.env`로 복사합니다.

```powershell
Copy-Item .\.env.example .\.env
notepad .\.env
```

`.env`의 `OPENAI_API_KEY=` 뒤에 API 키를 입력합니다.
`.env`는 `.gitignore`에 포함되므로 GitHub에 올라가지 않습니다.

## GitHub

```powershell
git init
git branch -M main
git add .
git commit -m "Build Flask ML prediction app with AI report"
```

GitHub CLI가 설치되어 있다면:

```powershell
gh auth login
gh repo create ml-flask-server --public --source=. --remote=origin --push
```

이미 원격 저장소를 만든 경우:

```powershell
git remote add origin https://github.com/<사용자명>/ml-flask-server.git
git push -u origin main
```

## Vercel

Node.js가 설치되어 있는지 확인합니다.

```powershell
node --version
npm --version
```

Vercel 로그인과 프로젝트 연결:

```powershell
npx vercel@latest login
npx vercel@latest link
```

OpenAI 키 등록:

```powershell
npx vercel@latest env add OPENAI_API_KEY production --sensitive
npx vercel@latest env add OPENAI_MODEL production
```

`OPENAI_MODEL` 값에는 다음을 입력합니다.

```text
gpt-5.4-mini
```

프로덕션 배포:

```powershell
npx vercel@latest --prod
```

환경변수를 나중에 변경한 경우 반드시 다시 배포해야 합니다.

```powershell
npx vercel@latest --prod
```
