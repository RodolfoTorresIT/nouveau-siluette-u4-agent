# 🩺 Nouveau Siluette - Sistema Agéntico de Triage Clínico (U4)

Este repositorio contiene la implementación agéntica basada en **LangGraph**, **Gemini 3.5 Flash Lite** y el protocolo **MCP (Model Context Protocol)** para la plataforma de telemedicina de **Nouveau Siluette**.

## 🚀 Características Principales
* **Triage Clínico Autónomo:** Evaluación automatizada de estudios de laboratorio (Salud Digna) y bioimpedancia.
* **Normatividad NOM-004:** Generación estructurada de notas médicas de atención asíncrona.
* **Control Human-in-the-Loop (HITL):** Interrupción de seguridad previa a la autorización del kit de Tirzepatida para firma de la médica supervisora (**Dra. María Itzel González Herrera**).
* **Despacho MCP Webhook:** Notificación HTTP POST síncrona a receptores externos consumiendo variables de entorno protegidas (`WEBHOOK_URL`).
* **Trazabilidad Completa:** Monitoreo activo mediante LangSmith.

## 🛠️ Requisitos e Instalación

1. Clonar el repositorio:
   ```bash
   git clone (https://github.com/RodolfoTorresIT/nouveau-siluette-u4-agent.git)
   cd nouveau-siluette-u4-agent
