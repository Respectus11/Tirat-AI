@echo off
cd /d "%~dp0"
npx eas build --profile preview --platform android --non-interactive

