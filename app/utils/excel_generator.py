import pandas as pd
import os
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

def generate_match_excel(results: Dict[str, Any], output_path: str) -> bool:
    """
    Generate a multi-sheet Excel file from match analysis results.
    
    Args:
        results: Dictionary containing match analysis data (from TrackingService)
        output_path: Path where the Excel file should be saved
        
    Returns:
        bool: True if generation was successful, False otherwise
    """
    try:
        metadata = results.get("metadata", {})
        frames = results.get("frames", [])
        
        if not frames:
            logger.warning("No frames found in results, generating empty-ish Excel.")
            
        # 1. Match Summary Sheet
        last_frame = frames[-1] if frames else {}
        possession = last_frame.get("possession", {})
        
        summary_data = {
            "Attribute": [
                "Match", 
                "Home Team", 
                "Away Team", 
                "Total Frames", 
                "FPS",
                "Home Possession (%)",
                "Away Possession (%)",
                "Home Possession Time",
                "Away Possession Time"
            ],
            "Value": [
                f"{metadata.get('home', {}).get('name', 'Home')} vs {metadata.get('away', {}).get('name', 'Away')}",
                metadata.get("home", {}).get("name", "Home"),
                metadata.get("away", {}).get("name", "Away"),
                len(frames),
                metadata.get("fps", 0),
                possession.get("home_pct", 0),
                possession.get("away_pct", 0),
                possession.get("home_time", "00:00"),
                possession.get("away_time", "00:00")
            ]
        }
        df_summary = pd.DataFrame(summary_data)
        
        # 2. Team Metrics Sheet
        metrics = last_frame.get("metrics", {})
        home_m = metrics.get("home", {})
        away_m = metrics.get("away", {})
        
        team_metrics_data = {
            "Metric": ["Passes", "Tackles", "Interceptions"],
            f"Home ({metadata.get('home', {}).get('abbr', 'HOME')})": [
                home_m.get("passes", 0),
                home_m.get("tackles", 0),
                home_m.get("interceptions", 0)
            ],
            f"Away ({metadata.get('away', {}).get('abbr', 'AWAY')})": [
                away_m.get("passes", 0),
                away_m.get("tackles", 0),
                away_m.get("interceptions", 0)
            ]
        }
        df_team_metrics = pd.DataFrame(team_metrics_data)
        
        # 3. Events Log Sheet (Tackles, Set Pieces, etc.)
        # We need to extract these from the 'results' if we updated TrackingService to include them
        events = []
        
        # Add Passes
        for p in results.get("passes", []):
            events.append({
                "Type": "Pass",
                "Team": p.get("team"),
                "Player ID": p.get("player_id"),
                "Start Frame": p.get("start_frame"),
                "End Frame": p.get("end_frame"),
                "Successful": p.get("successful", True)
            })
            
        # Add Tackles
        for t in results.get("tackles", []):
            events.append({
                "Type": "Tackle",
                "Team": t.get("defender_team"),
                "Defender ID": t.get("defender_id"),
                "Attacker ID": t.get("attacker_id"),
                "Frame": t.get("frame_number"),
                "Result": "Successful" # Assuming successful if in list for now
            })
            
        # Add Set Pieces
        for s in results.get("set_pieces", []):
            events.append({
                "Type": "Set Piece",
                "Team": s.get("team"),
                "Type Detail": s.get("type"),
                "Frame": s.get("frame_number"),
                "Description": s.get("description", "")
            })
            
        df_events = pd.DataFrame(events) if events else pd.DataFrame(columns=["Type", "Team", "Frame", "Details"])
        
        # 4. Player Statistics Sheet (Aggregate from frames)
        # This can be very large, maybe just summary per player
        player_stats = {}
        for frame in frames:
            for p in frame.get("players", []):
                p_id = p.get("id")
                if p_id not in player_stats:
                    player_stats[p_id] = {"Team": p.get("team"), "Frames Present": 0}
                player_stats[p_id]["Frames Present"] += 1
                
        player_list = []
        for p_id, stats in player_stats.items():
            player_list.append({
                "Player ID": p_id,
                "Team": stats["Team"],
                "Total Play Time (Frames)": stats["Frames Present"],
                "Estimated Time (s)": round(stats["Frames Present"] / metadata.get("fps", 1), 2)
            })
        df_players = pd.DataFrame(player_list)
        
        # Write to Excel
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            df_summary.to_excel(writer, sheet_name='Match Summary', index=False)
            df_team_metrics.to_excel(writer, sheet_name='Team Metrics', index=False)
            df_events.to_excel(writer, sheet_name='Events Log', index=False)
            df_players.to_excel(writer, sheet_name='Player Stats', index=False)
            
        logger.info(f"Excel report generated at: {output_path}")
        return True
    except Exception as e:
        logger.error(f"Error generating Excel report: {str(e)}", exc_info=True)
        return False
