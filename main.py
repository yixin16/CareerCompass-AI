"""
Ultra-Intelligent CareerCompass AI - Main Entry Point
Features:
1. BERT Semantic Analysis
2. Search Engine Dorking (Scraper)
3. Vector Matching
4. Dynamic Roadmaps
5. Visual Analytics (Charts)
6. GenAI Cover Letters (Groq)
7. Detailed CSV/JSON Reporting
"""

import sys
import os
from pathlib import Path
from datetime import datetime

# Add core and utils to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    JOB_SEARCH_KEYWORDS,
    JOB_SEARCH_LOCATION,
    TOTAL_MAX_JOBS,
    OUTPUT_DIR
)
from utils.logger import logger
from core.resume_parser import ResumeParser
from core.cover_letter_generator import CoverLetterGenerator # AI Writer
from core.pipeline import CareerAnalysisPipeline
from utils.report_generator import ReportGenerator           # CSV/JSON
from utils.helpers import configure_console_encoding, print_banner, print_summary


def main():
    """Main execution flow."""
    configure_console_encoding()

    # Print welcome banner
    print_banner()
    
    try:
        # ========================================
        # STEP 1: LOAD & PARSE RESUME
        # ========================================
        logger.info("="*80)
        logger.info("STEP 1: LOADING RESUME")
        logger.info("="*80)
        
        resume_path = ResumeParser.find_resume()
        if not resume_path:
            logger.error("❌ No resume found in sample_data/resumes/")
            logger.info("💡 Place your resume (PDF/DOCX/TXT) in: sample_data/resumes/")
            return
        
        logger.info(f"📄 Found: {resume_path.name}")
        
        logger.info("\n" + "="*80)
        logger.info("STEP 2-6: RUNNING SHARED ANALYSIS PIPELINE")
        logger.info("="*80)
        logger.info(f"Keywords: {', '.join(JOB_SEARCH_KEYWORDS)}")
        logger.info(f"Location: {JOB_SEARCH_LOCATION}")

        pipeline = CareerAnalysisPipeline(output_dir=OUTPUT_DIR)
        result = pipeline.run_resume_market_analysis(
            resume_path=resume_path,
            keywords=JOB_SEARCH_KEYWORDS,
            location=JOB_SEARCH_LOCATION,
            max_jobs=TOTAL_MAX_JOBS,
            progress=logger.info,
        )

        resume_text = result["resume_text"]
        resume_profile = result["profile"]
        jobs = result["jobs"]
        match_results = result["matches"]
        gap_analysis = result["gaps"]
        learning_roadmap = result["roadmap"]

        if not resume_text or len(resume_text) < 100:
            logger.error("❌ Could not extract text from resume or file is too short")
            return

        logger.info(f"✓ Extracted {len(resume_text)} characters")
        logger.info(f"✓ Analysis complete")
        logger.info(f"  📊 Career Level: {resume_profile.get('career_level', 'N/A')}")
        logger.info(f"  💼 Experience: {resume_profile.get('experience', {}).get('total_years', 0)} years")
        logger.info(f"  🎯 Total Identified Skills: {resume_profile.get('total_skills', 0)}")

        if not jobs:
            logger.warning("⚠️ No jobs found. Check internet connection.")
            return

        logger.info(f"✓ Collected {len(jobs)} jobs for analysis")
        logger.info(f"✓ Successfully matched {len(match_results)} jobs using AI")

        # Safe retrieval of gaps
        critical_gaps = gap_analysis.get('critical_gaps', [])
        medium_gaps = gap_analysis.get('medium_priority_gaps', [])

        logger.info(f"✓ Identified {len(gap_analysis.get('detailed_analysis', []))} unique skill clusters")
        logger.info(f"  🔴 Critical: {len(critical_gaps)}")
        logger.info(f"  🟢 Medium: {len(medium_gaps)}")

        logger.info(f"✓ Roadmap created dynamically")
        logger.info(f"  📚 Skills mapped: {learning_roadmap.get('total_skills', 0)}")
        
        # ========================================
        # STEP 7: GENERATE VISUALS & COVER LETTERS
        # ========================================
        logger.info("\n" + "="*80)
        logger.info("STEP 7: GENERATING VISUALS & AI ASSETS")
        logger.info("="*80)
        
        logger.info(f"  ✓ Created charts in output folder")

        # 2. AI Cover Letters
        writer = CoverLetterGenerator()
        logger.info("  ✍️ Generating cover letters for top 3 matches...")
        
        # Only generate for matches that are at least "Fair" (> 40%)
        viable_matches = [m for m in match_results if m['overall_score'] > 0.4][:3]
        
        for i, match in enumerate(viable_matches):
            try:
                # Pass the FULL resume profile so we can get contact info
                letter = writer.generate_cover_letter(resume_profile, match)
                
                company_safe = "".join(c for c in match['company'] if c.isalnum()).strip()
                filename = f"COVER_LETTER_{i+1}_{company_safe}.txt"
                
                with open(OUTPUT_DIR / filename, "w", encoding="utf-8") as f:
                    f.write(letter)
            except Exception as e:
                logger.warning(f"  ⚠️ Failed to write letter {i+1}: {e}")

        # ========================================
        # STEP 8: GENERATE DATA REPORTS (RESTORED!)
        # ========================================
        logger.info("\n" + "="*80)
        logger.info("STEP 8: FINALIZING CSV/JSON REPORTS")
        logger.info("="*80)
        
        # This is the logic that was missing!
        report_gen = ReportGenerator(output_dir=OUTPUT_DIR)
        
        report_paths = report_gen.generate_all_reports(
            resume_profile=resume_profile,
            match_results=match_results,
            gap_analysis=gap_analysis,
            learning_roadmap=learning_roadmap
        )
        
        for report_type, path in report_paths.items():
            logger.info(f"  ✓ {report_type.replace('_', ' ').title()}: {path.name}")
        
        # ========================================
        # SUMMARY & END
        # ========================================
        print_summary(
            resume_profile=resume_profile,
            match_results=match_results,
            gap_analysis=gap_analysis,
            learning_roadmap=learning_roadmap,
            report_paths=report_paths
        )
        
        logger.info("\n" + "="*80)
        logger.info("✅ ANALYSIS COMPLETE!")
        logger.info("="*80)
        logger.info(f"\n📁 All reports saved to: {OUTPUT_DIR.resolve()}\n")
        
    except KeyboardInterrupt:
        logger.info("\n\n⚠️ Analysis interrupted by user")
        sys.exit(0)
    
    except ImportError as ie:
        logger.error(f"\n❌ Missing Dependency: {ie}")
        sys.exit(1)

    except Exception as e:
        logger.error(f"\n❌ Critical error: {e}", exc_info=True)
        logger.error("Check logs/resume_analyzer.log for details")
        sys.exit(1)


if __name__ == "__main__":
    main()
