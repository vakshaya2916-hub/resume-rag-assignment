"""Generate a fully fictional, reproducible resume and job-description dataset.

The dataset contains 36 candidates across six professional families and three
file formats (PDF, DOCX, TXT). No real personal data is used.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    name: str
    title: str
    years: int
    skills: tuple[str, ...]
    education: str
    city: str
    group: str
    certification: str


def c(
    name: str,
    title: str,
    years: int,
    skills: str,
    education: str,
    city: str,
    group: str,
    certification: str,
) -> CandidateSpec:
    return CandidateSpec(
        name=name,
        title=title,
        years=years,
        skills=tuple(part.strip() for part in skills.split(",")),
        education=education,
        city=city,
        group=group,
        certification=certification,
    )


CANDIDATES: tuple[CandidateSpec, ...] = (
    # Machine learning and AI
    c("John Doe", "Senior Machine Learning Engineer", 7, "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, scikit-learn, SQL, AWS, MLOps, Docker", "Master's in Computer Science", "Austin, TX", "ml", "AWS Certified Machine Learning - Specialty"),
    c("Priya Nair", "Data Scientist", 5, "Python, Machine Learning, Statistics, Pandas, NumPy, scikit-learn, SQL, Tableau, AWS, MLOps", "Master's in Data Science", "Bengaluru, India", "ml", "TensorFlow Developer Certificate"),
    c("Miguel Santos", "NLP Engineer", 4, "Python, NLP, Generative AI, Machine Learning, PyTorch, TensorFlow, FastAPI, Docker, GCP, SQL", "Master's in Artificial Intelligence", "Madrid, Spain", "ml", "Google Professional Machine Learning Engineer"),
    c("Sarah Chen", "Computer Vision Engineer", 6, "Python, Computer Vision, Deep Learning, Machine Learning, PyTorch, TensorFlow, NumPy, Docker, AWS, MLOps", "Master's in Electrical Engineering", "Seattle, WA", "ml", "NVIDIA Deep Learning Institute Certificate"),
    c("Ahmed Khan", "AI Research Engineer", 3, "Python, Generative AI, NLP, Deep Learning, PyTorch, Machine Learning, FastAPI, Docker, Azure, Git", "PhD in Computer Science", "Toronto, Canada", "ml", "Microsoft Azure AI Engineer Associate"),
    c("Emily Johnson", "Junior Data Analyst", 2, "Python, SQL, Excel, Power BI, Tableau, Statistics, Pandas, Business Analysis, Git", "Bachelor's in Information Systems", "Chicago, IL", "ml", "Microsoft Power BI Data Analyst"),
    # Software engineering and application development
    c("David Kim", "Senior Python Backend Engineer", 8, "Python, Django, FastAPI, REST APIs, Microservices, PostgreSQL, Redis, Docker, Kubernetes, AWS, CI/CD", "Bachelor's in Computer Engineering", "San Francisco, CA", "web", "AWS Certified Developer - Associate"),
    c("Aisha Patel", "Full Stack Developer", 5, "TypeScript, JavaScript, React, Node.js, Python, FastAPI, REST APIs, PostgreSQL, Docker, GitHub Actions, Agile", "Bachelor's in Computer Science", "London, UK", "web", "Meta Front-End Developer Certificate"),
    c("Carlos Rivera", "Java Backend Developer", 7, "Java, Spring Boot, REST APIs, Microservices, PostgreSQL, Kafka, Docker, Kubernetes, AWS, Jenkins, Git", "Bachelor's in Software Engineering", "Mexico City, Mexico", "web", "Oracle Certified Professional Java Developer"),
    c("Sophia Martin", "Frontend Engineer", 4, "TypeScript, JavaScript, React, HTML, CSS, REST APIs, GraphQL, Cypress, Git, Agile, UX Design", "Bachelor's in Computer Science", "Paris, France", "web", "Professional Scrum Developer"),
    c("Noah Williams", ".NET Software Engineer", 6, "C#, Azure, REST APIs, Microservices, SQL, PostgreSQL, Docker, Kubernetes, CI/CD, Git, Agile", "Bachelor's in Information Technology", "Denver, CO", "web", "Microsoft Azure Developer Associate"),
    c("Meera Iyer", "Mobile Application Developer", 5, "Flutter, React Native, Android, iOS, JavaScript, REST APIs, Firebase, Git, Agile, UX Design", "Bachelor's in Computer Applications", "Hyderabad, India", "web", "Google Associate Android Developer"),
    # Cloud, DevOps, platform, and reliability
    c("Liam Brown", "Senior DevOps Engineer", 7, "AWS, Kubernetes, Terraform, Docker, CI/CD, Python, Linux, Ansible, Jenkins, Monitoring, Git", "Bachelor's in Computer Science", "Dublin, Ireland", "cloud", "AWS Certified DevOps Engineer - Professional"),
    c("Rohan Gupta", "Cloud Infrastructure Engineer", 5, "Azure, Kubernetes, Terraform, Docker, CI/CD, Python, Linux, Ansible, Monitoring, GitHub Actions", "Bachelor's in Electronics Engineering", "Pune, India", "cloud", "Microsoft Azure Solutions Architect Expert"),
    c("Isabella Rossi", "Site Reliability Engineer", 6, "GCP, Kubernetes, Terraform, Docker, SRE, Python, Linux, CI/CD, Monitoring, Incident Response, Git", "Master's in Computer Engineering", "Milan, Italy", "cloud", "Google Professional Cloud DevOps Engineer"),
    c("Ethan Miller", "Platform Engineer", 8, "AWS, Azure, Kubernetes, Terraform, Docker, Python, Go, Linux, CI/CD, Monitoring, GitHub Actions", "Bachelor's in Computer Science", "Portland, OR", "cloud", "Certified Kubernetes Administrator"),
    c("Fatima Zahra", "Linux Systems Engineer", 4, "Linux, Ansible, Python, Docker, AWS, Azure, CI/CD, Monitoring, Git, Cybersecurity", "Bachelor's in Network Engineering", "Casablanca, Morocco", "cloud", "Red Hat Certified Engineer"),
    c("Lucas Silva", "Cloud Support Engineer", 3, "AWS, Azure, Linux, Docker, Python, Terraform, Incident Response, Monitoring, Git, Jira", "Bachelor's in Information Technology", "São Paulo, Brazil", "cloud", "AWS Certified SysOps Administrator"),
    # Security
    c("Olivia Davis", "Cybersecurity Analyst", 6, "Cybersecurity, SIEM, Splunk, Incident Response, Python, Cloud Security, Risk Management, Linux, AWS, Compliance", "Bachelor's in Cybersecurity", "Boston, MA", "security", "CompTIA Security+"),
    c("Benjamin Wilson", "Cloud Security Engineer", 7, "Cloud Security, AWS, Azure, Cybersecurity, SIEM, Incident Response, Terraform, Python, Compliance, Risk Management", "Master's in Information Security", "Atlanta, GA", "security", "Certified Cloud Security Professional"),
    c("Nandini Rao", "SOC Analyst", 3, "SIEM, Splunk, Incident Response, Cybersecurity, Python, Linux, Cloud Security, Risk Management, Jira, Git", "Bachelor's in Computer Science", "Chennai, India", "security", "CompTIA CySA+"),
    c("Henry Clark", "Penetration Tester", 5, "Penetration Testing, Application Security, Cybersecurity, Python, Linux, Cloud Security, Incident Response, Risk Management, Git, REST APIs", "Bachelor's in Cybersecurity", "Manchester, UK", "security", "Offensive Security Certified Professional"),
    c("Zainab Ali", "Governance Risk and Compliance Specialist", 6, "Compliance, Risk Management, Cybersecurity, Cloud Security, Business Analysis, Jira, Azure, AWS, Incident Response, Agile", "Master's in Information Assurance", "Dubai, UAE", "security", "Certified Information Systems Auditor"),
    c("Jacob Thompson", "Application Security Engineer", 4, "Application Security, Penetration Testing, Cybersecurity, Python, Java, REST APIs, Docker, Kubernetes, CI/CD, Git", "Bachelor's in Software Engineering", "Raleigh, NC", "security", "GIAC Web Application Penetration Tester"),
    # Data engineering, BI, and analytics
    c("Grace Lee", "Senior Data Engineer", 7, "Python, SQL, Spark, Airflow, ETL, AWS, Data Warehousing, Snowflake, Docker, Git, CI/CD", "Master's in Data Engineering", "New York, NY", "data", "Databricks Certified Data Engineer Professional"),
    c("Arjun Menon", "Analytics Engineer", 5, "SQL, Python, dbt, Snowflake, ETL, Data Warehousing, Airflow, Tableau, AWS, Git, Statistics", "Bachelor's in Computer Science", "Kochi, India", "data", "dbt Analytics Engineering Certification"),
    c("Chloe Bernard", "Business Intelligence Analyst", 4, "SQL, Power BI, Tableau, Excel, Statistics, Business Analysis, Data Warehousing, Python, Agile, Jira", "Master's in Business Analytics", "Lyon, France", "data", "Microsoft Power BI Data Analyst"),
    c("Samuel Green", "Database and ETL Developer", 6, "SQL, Python, ETL, PostgreSQL, MySQL, Data Warehousing, Airflow, AWS, Linux, Git, CI/CD", "Bachelor's in Information Systems", "Phoenix, AZ", "data", "Oracle Database SQL Certified Associate"),
    c("Kavya Reddy", "Big Data Engineer", 5, "Python, SQL, Spark, ETL, Airflow, GCP, BigQuery, Data Warehousing, Docker, Kubernetes, Git", "Master's in Computer Science", "Bengaluru, India", "data", "Google Professional Data Engineer"),
    c("Daniel White", "Product Data Analyst", 3, "SQL, Python, Statistics, Tableau, Excel, Product Management, Business Analysis, dbt, Snowflake, Agile", "Bachelor's in Economics", "Nashville, TN", "data", "Tableau Desktop Specialist"),
    # QA, product, design, and analysis
    c("Hannah Moore", "Senior QA Automation Engineer", 6, "Test Automation, Selenium, Playwright, Python, Java, API Testing, Pytest, CI/CD, Docker, Git, Agile", "Bachelor's in Computer Science", "Leeds, UK", "qa", "ISTQB Test Automation Engineer"),
    c("Vivek Shah", "Software Development Engineer in Test", 5, "Test Automation, Selenium, Cypress, Java, Python, API Testing, REST APIs, Jenkins, CI/CD, Git, Agile", "Bachelor's in Information Technology", "Ahmedabad, India", "qa", "ISTQB Advanced Test Analyst"),
    c("Lily Anderson", "Quality Assurance Analyst", 3, "Selenium, API Testing, Jira, Agile, SQL, Test Automation, Postman, Git, Business Analysis", "Bachelor's in Software Engineering", "Minneapolis, MN", "qa", "ISTQB Foundation Level"),
    c("Mohammed Farooq", "Technical Product Manager", 8, "Product Management, Agile, Jira, Business Analysis, SQL, AWS, REST APIs, UX Design, Git, Risk Management", "MBA in Technology Management", "Abu Dhabi, UAE", "qa", "Certified Scrum Product Owner"),
    c("Emma Taylor", "UX Product Designer", 5, "UX Design, Product Management, Agile, Figma, Business Analysis, HTML, CSS, Jira, User Research", "Bachelor's in Interaction Design", "Melbourne, Australia", "qa", "Google UX Design Certificate"),
    c("Ryan Cooper", "Senior Business Analyst", 4, "Business Analysis, SQL, Jira, Agile, Product Management, Power BI, Excel, Risk Management, REST APIs, Tableau", "Master's in Business Administration", "Charlotte, NC", "qa", "IIBA Certified Business Analysis Professional"),
)


GROUP_CONTENT: dict[str, dict[str, Any]] = {
    "ml": {
        "summary": "builds data-driven products from experimentation through monitored production deployment",
        "companies": ("Northstar AI", "BluePeak Analytics", "VisionWorks Labs"),
        "bullets": (
            "Designed and deployed {skill1} solutions that improved model quality by 18% while reducing inference latency by 31%.",
            "Built reproducible {skill2} pipelines with automated validation, versioning, monitoring, and rollback controls.",
            "Partnered with product and data teams to translate ambiguous requirements into measurable experiments and production APIs.",
            "Mentored engineers on testing, documentation, responsible model evaluation, and operational readiness.",
        ),
        "project": "Created a production portfolio project combining {skill1}, {skill2}, and {skill3} with documented evaluation metrics.",
    },
    "web": {
        "summary": "delivers reliable customer-facing software and scalable backend services",
        "companies": ("Orbit Software", "Maple Commerce", "BrightApps Studio"),
        "bullets": (
            "Delivered {skill1} services and interfaces used by more than 120,000 monthly users with 99.95% availability.",
            "Modernized a legacy platform using {skill2}, automated tests, and incremental deployment controls.",
            "Designed secure {skill3} integrations, improving response time by 36% and reducing production defects.",
            "Reviewed designs and code, documented trade-offs, and coached team members during Agile delivery.",
        ),
        "project": "Built an end-to-end application using {skill1}, {skill2}, and {skill3}, including automated tests and deployment documentation.",
    },
    "cloud": {
        "summary": "automates cloud infrastructure and improves platform reliability, security, and developer experience",
        "companies": ("CloudBridge Systems", "Nimbus Platforms", "ReliableOps"),
        "bullets": (
            "Automated multi-environment infrastructure with {skill1} and {skill2}, reducing provisioning time from days to under one hour.",
            "Operated container platforms using {skill3}, capacity planning, monitoring, and safe release practices.",
            "Improved CI/CD reliability and reduced failed deployments by 42% through policy checks and reusable pipelines.",
            "Led incident reviews and implemented measurable reliability actions across Linux and cloud services.",
        ),
        "project": "Created an infrastructure-as-code reference platform using {skill1}, {skill2}, and {skill3} with dashboards and runbooks.",
    },
    "security": {
        "summary": "protects systems through detection, investigation, secure design, and risk-based controls",
        "companies": ("Sentinel Defense", "TrustWave Consulting", "SecureCore Labs"),
        "bullets": (
            "Investigated security events with {skill1} and {skill2}, reducing mean time to contain incidents by 34%.",
            "Automated evidence collection and control validation using {skill3}, improving audit readiness and analyst capacity.",
            "Performed threat modeling and risk assessments for cloud and application changes before production release.",
            "Produced incident reports, remediation plans, and practical security guidance for engineering stakeholders.",
        ),
        "project": "Developed a security detection and response lab using {skill1}, {skill2}, and {skill3} with repeatable investigation playbooks.",
    },
    "data": {
        "summary": "turns operational data into trusted pipelines, analytical models, and decision-ready insights",
        "companies": ("DataRiver Solutions", "InsightWorks", "MetricForge"),
        "bullets": (
            "Built {skill1} and {skill2} pipelines processing more than 40 million records per day with quality checks and lineage.",
            "Modeled curated datasets with {skill3}, reducing dashboard refresh time by 47% and reconciliation defects by 28%.",
            "Partnered with analysts and business owners to define metrics, tests, retention rules, and service expectations.",
            "Implemented monitoring, documentation, and cost controls for cloud data workloads.",
        ),
        "project": "Created a batch and analytical data platform using {skill1}, {skill2}, and {skill3}, including data quality metrics.",
    },
    "qa": {
        "summary": "improves product quality through clear requirements, user-focused design, and repeatable delivery practices",
        "companies": ("QualityFirst Digital", "ProductLab", "CustomerPath Solutions"),
        "bullets": (
            "Created {skill1} workflows that increased release coverage and shortened regression cycles by 39%.",
            "Used {skill2} and {skill3} to identify high-risk scenarios, clarify acceptance criteria, and prevent escaped defects.",
            "Collaborated with engineering, design, and product stakeholders during planning, reviews, and release readiness.",
            "Maintained traceable documentation, dashboards, and continuous-improvement actions across Agile teams.",
        ),
        "project": "Delivered a portfolio case study using {skill1}, {skill2}, and {skill3}, with objectives, evidence, and measured outcomes.",
    },
}


JOB_DESCRIPTIONS: dict[str, str] = {
    "senior_machine_learning_engineer.txt": """Senior Machine Learning Engineer

We are hiring a Senior Machine Learning Engineer to build, deploy, and monitor predictive services for customer-facing products.

Required: 5+ years of professional experience with Python and Machine Learning.
Critical skills: Python, Machine Learning, SQL, MLOps, Docker, and either TensorFlow or PyTorch.
The engineer will create training pipelines, production APIs, model evaluation, monitoring, and cloud deployment workflows.
Preferred: AWS, Deep Learning, Generative AI, FastAPI, and experience mentoring engineers.
Education: Bachelor's degree in computer science, data science, engineering, or a related field.
""",
    "cloud_devops_engineer.txt": """Cloud DevOps Engineer

Join the platform team responsible for repeatable cloud delivery and reliable container infrastructure.

Required: 5+ years of professional experience and hands-on Kubernetes plus CI/CD delivery.
Critical skills: AWS, Kubernetes, Terraform, Docker, Python, Linux, CI/CD, and Monitoring.
Responsibilities include infrastructure as code, cluster operations, automated releases, incident reviews, capacity planning, and operational documentation.
Preferred: Azure or GCP, Ansible, Jenkins, GitHub Actions, and SRE practices.
Education: Bachelor's degree or equivalent practical experience.
""",
    "senior_data_engineer.txt": """Senior Data Engineer

The analytics platform team needs an engineer to design reliable batch pipelines and curated data products.

Required: 4+ years of professional experience with Python, SQL, and ETL pipelines.
Critical skills: Python, SQL, ETL, Spark, Airflow, Data Warehousing, and a cloud platform.
The role owns data quality checks, orchestration, lineage, performance tuning, and stakeholder-ready documentation.
Preferred: Snowflake, BigQuery, dbt, Docker, CI/CD, and experience with high-volume datasets.
Education: Bachelor's degree in computer science, engineering, or a quantitative discipline.
""",
    "full_stack_developer.txt": """Full Stack Developer

We are building a modern web platform and need an engineer comfortable across frontend and backend delivery.

Required: 4+ years of professional experience with React, TypeScript, and REST APIs.
Critical skills: React, TypeScript, JavaScript, REST APIs, Node.js, Python, PostgreSQL, Git, and Agile.
Responsibilities include accessible interfaces, API integration, automated tests, performance improvements, and production support.
Preferred: FastAPI, GraphQL, Docker, CI/CD, Cypress, and cloud deployment experience.
Education: Bachelor's degree or equivalent software engineering experience.
""",
    "cybersecurity_analyst.txt": """Cybersecurity Analyst

The security operations team is seeking an analyst to detect, investigate, and communicate security incidents.

Required: 3+ years of professional experience with SIEM and Incident Response.
Critical skills: Cybersecurity, SIEM, Splunk, Incident Response, Python, Linux, Cloud Security, and Risk Management.
The analyst will triage alerts, automate evidence collection, document investigations, support threat hunting, and coordinate remediation.
Preferred: AWS or Azure, Compliance experience, penetration testing awareness, and security certifications.
Education: Bachelor's degree in cybersecurity, computer science, or equivalent experience.
""",
    "qa_automation_engineer.txt": """QA Automation Engineer

We need an engineer to expand automated regression coverage for web services and user interfaces.

Required: 4+ years of professional experience with Test Automation and Selenium.
Critical skills: Test Automation, Selenium, Playwright, Python, Java, API Testing, Pytest, CI/CD, Git, and Agile.
The role designs maintainable test frameworks, validates REST APIs, improves pipeline feedback, and investigates release risks.
Preferred: Cypress, Docker, Jenkins, performance testing, and ISTQB certification.
Education: Bachelor's degree in computer science or equivalent practical experience.
""",
}


GOLD_LABEL_NAMES: dict[str, tuple[str, ...]] = {
    "senior_machine_learning_engineer.txt": ("John Doe", "Priya Nair", "Sarah Chen", "Miguel Santos", "Ahmed Khan"),
    "cloud_devops_engineer.txt": ("Liam Brown", "Ethan Miller", "Rohan Gupta", "Isabella Rossi", "Fatima Zahra", "David Kim"),
    "senior_data_engineer.txt": ("Grace Lee", "Kavya Reddy", "Arjun Menon", "Samuel Green", "Priya Nair", "Daniel White"),
    "full_stack_developer.txt": ("Aisha Patel", "Sophia Martin", "David Kim", "Noah Williams", "Carlos Rivera", "Meera Iyer"),
    "cybersecurity_analyst.txt": ("Olivia Davis", "Nandini Rao", "Benjamin Wilson", "Henry Clark", "Jacob Thompson", "Zainab Ali"),
    "qa_automation_engineer.txt": ("Hannah Moore", "Vivek Shah", "Lily Anderson", "Sophia Martin", "Jacob Thompson"),
}


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def email_for(name: str) -> str:
    return slugify(name).replace("_", ".") + "@example.com"


def phone_for(index: int) -> str:
    return f"+1 (555) {200 + index:03d}-{1100 + index:04d}"


def sections_for(candidate: CandidateSpec, index: int) -> dict[str, Any]:
    content = GROUP_CONTENT[candidate.group]
    selected = candidate.skills[:3]
    skill1, skill2, skill3 = (selected + selected[:1] + selected[:1])[:3]
    current_year = 2026
    start_year = current_year - candidate.years
    midpoint = current_year - max(2, min(candidate.years - 1, candidate.years // 2 + 1))
    companies = content["companies"]
    bullets = [
        bullet.format(skill1=skill1, skill2=skill2, skill3=skill3)
        for bullet in content["bullets"]
    ]
    summary = (
        f"{candidate.title} with {candidate.years} years of professional experience who "
        f"{content['summary']}. Known for practical communication, measurable outcomes, "
        "clean documentation, and dependable cross-functional delivery."
    )
    return {
        "name": candidate.name,
        "title": candidate.title,
        "contact": f"{candidate.city} | {email_for(candidate.name)} | {phone_for(index)}",
        "summary": summary,
        "skills": list(candidate.skills),
        "experience": [
            {
                "company": companies[0],
                "role": candidate.title,
                "dates": f"{midpoint} - Present",
                "bullets": bullets[:3],
            },
            {
                "company": companies[1],
                "role": candidate.title.replace("Senior ", ""),
                "dates": f"{start_year} - {midpoint}",
                "bullets": [bullets[3], bullets[1]],
            },
        ],
        "education": candidate.education + " | Fictional State University",
        "project": content["project"].format(skill1=skill1, skill2=skill2, skill3=skill3),
        "certification": candidate.certification,
    }


def plain_text(sections: dict[str, Any]) -> str:
    lines = [sections["name"], sections["title"], sections["contact"], ""]
    lines += ["PROFESSIONAL SUMMARY", sections["summary"], ""]
    lines += ["TECHNICAL SKILLS", ", ".join(sections["skills"]), ""]
    lines += ["PROFESSIONAL EXPERIENCE"]
    for role in sections["experience"]:
        lines.append(f"{role['role']} | {role['company']} | {role['dates']}")
        lines.extend(f"- {bullet}" for bullet in role["bullets"])
        lines.append("")
    lines += ["EDUCATION", sections["education"], ""]
    lines += ["PROJECTS", sections["project"], ""]
    lines += ["CERTIFICATIONS", sections["certification"], ""]
    return "\n".join(lines).strip() + "\n"


def write_txt(path: Path, sections: dict[str, Any]) -> None:
    path.write_text(plain_text(sections), encoding="utf-8")


def write_docx(path: Path, sections: dict[str, Any]) -> None:
    document = Document()
    section = document.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.75)
    section.right_margin = Inches(0.75)

    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.5)

    name = document.add_paragraph()
    name.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = name.add_run(sections["name"])
    run.bold = True
    run.font.size = Pt(20)
    run.font.color.rgb = RGBColor(31, 78, 121)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run(sections["title"])
    run.bold = True
    run.font.size = Pt(11.5)

    contact = document.add_paragraph()
    contact.alignment = WD_ALIGN_PARAGRAPH.CENTER
    contact.add_run(sections["contact"])

    def heading(text: str) -> None:
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.space_before = Pt(7)
        paragraph.paragraph_format.space_after = Pt(3)
        run = paragraph.add_run(text.upper())
        run.bold = True
        run.font.size = Pt(11)
        run.font.color.rgb = RGBColor(31, 78, 121)

    heading("Professional Summary")
    document.add_paragraph(sections["summary"])
    heading("Technical Skills")
    document.add_paragraph(", ".join(sections["skills"]))
    heading("Professional Experience")
    for role in sections["experience"]:
        paragraph = document.add_paragraph()
        run = paragraph.add_run(f"{role['role']} | {role['company']} | {role['dates']}")
        run.bold = True
        for bullet in role["bullets"]:
            document.add_paragraph(bullet, style="List Bullet")
    heading("Education")
    document.add_paragraph(sections["education"])
    heading("Projects")
    document.add_paragraph(sections["project"])
    heading("Certifications")
    document.add_paragraph(sections["certification"])
    document.save(path)


def write_pdf(path: Path, sections: dict[str, Any]) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ResumeName",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            leading=21,
            textColor=colors.HexColor("#1F4E79"),
            alignment=TA_CENTER,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResumeTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            alignment=TA_CENTER,
            spaceAfter=2,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResumeContact",
            parent=styles["Normal"],
            fontSize=8.7,
            leading=11,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#555555"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ResumeHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=12,
            textColor=colors.HexColor("#1F4E79"),
            spaceBefore=6,
            spaceAfter=2,
        )
    )
    body = ParagraphStyle(
        name="ResumeBody",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8.7,
        leading=11.1,
        spaceAfter=3,
    )
    role_style = ParagraphStyle(
        name="Role",
        parent=body,
        fontName="Helvetica-Bold",
        spaceBefore=3,
        spaceAfter=1,
    )
    bullet_style = ParagraphStyle(
        name="BulletBody",
        parent=body,
        leftIndent=11,
        firstLineIndent=0,
        spaceAfter=1,
    )

    document = SimpleDocTemplate(
        str(path),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=f"{sections['name']} Resume",
        author="Fictional Assignment Dataset",
    )
    story: list[Any] = [
        Paragraph(sections["name"], styles["ResumeName"]),
        Paragraph(sections["title"], styles["ResumeTitle"]),
        Paragraph(sections["contact"], styles["ResumeContact"]),
        Paragraph("PROFESSIONAL SUMMARY", styles["ResumeHeading"]),
        Paragraph(sections["summary"], body),
        Paragraph("TECHNICAL SKILLS", styles["ResumeHeading"]),
        Paragraph(", ".join(sections["skills"]), body),
        Paragraph("PROFESSIONAL EXPERIENCE", styles["ResumeHeading"]),
    ]
    for role in sections["experience"]:
        story.append(Paragraph(f"{role['role']} | {role['company']} | {role['dates']}", role_style))
        story.append(
            ListFlowable(
                [ListItem(Paragraph(bullet, bullet_style)) for bullet in role["bullets"]],
                bulletType="bullet",
                start="circle",
                leftIndent=14,
                bulletFontSize=5,
                spaceAfter=2,
            )
        )
    story += [
        Paragraph("EDUCATION", styles["ResumeHeading"]),
        Paragraph(sections["education"], body),
        Paragraph("PROJECTS", styles["ResumeHeading"]),
        Paragraph(sections["project"], body),
        Paragraph("CERTIFICATIONS", styles["ResumeHeading"]),
        Paragraph(sections["certification"], body),
    ]
    document.build(story)


def generate(root: Path, *, clean: bool = True) -> dict[str, Any]:
    resumes_dir = root / "data" / "resumes"
    jobs_dir = root / "data" / "job_descriptions"
    evaluation_dir = root / "data" / "evaluation"
    if clean:
        shutil.rmtree(resumes_dir, ignore_errors=True)
        shutil.rmtree(jobs_dir, ignore_errors=True)
    resumes_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    filename_by_name: dict[str, str] = {}
    format_counts = {"pdf": 0, "docx": 0, "txt": 0}
    for index, candidate in enumerate(CANDIDATES, start=1):
        extension = ("pdf", "docx", "txt")[(index - 1) % 3]
        filename = f"{index:02d}_{slugify(candidate.name)}.{extension}"
        filename_by_name[candidate.name] = filename
        sections = sections_for(candidate, index)
        path = resumes_dir / filename
        if extension == "pdf":
            write_pdf(path, sections)
        elif extension == "docx":
            write_docx(path, sections)
        else:
            write_txt(path, sections)
        format_counts[extension] += 1

    for filename, content in JOB_DESCRIPTIONS.items():
        (jobs_dir / filename).write_text(content.strip() + "\n", encoding="utf-8")

    gold = {
        filename: [filename_by_name[name] for name in names]
        for filename, names in GOLD_LABEL_NAMES.items()
    }
    (evaluation_dir / "gold_labels.json").write_text(
        json.dumps(gold, indent=2), encoding="utf-8"
    )
    manifest = {
        "fictional_data_notice": "All names, emails, phone numbers, employers, and achievements are synthetic.",
        "resume_count": len(CANDIDATES),
        "job_description_count": len(JOB_DESCRIPTIONS),
        "format_counts": format_counts,
        "candidates": [
            {
                "name": candidate.name,
                "filename": filename_by_name[candidate.name],
                "title": candidate.title,
                "years": candidate.years,
                "group": candidate.group,
                "skills": list(candidate.skills),
            }
            for candidate in CANDIDATES
        ],
    }
    (root / "data" / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic resume RAG dataset.")
    parser.add_argument("--root", default=Path(__file__).resolve().parent)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args(argv)
    manifest = generate(Path(args.root), clean=not args.no_clean)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
