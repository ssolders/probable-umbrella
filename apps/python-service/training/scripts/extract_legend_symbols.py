#!/usr/bin/env python3
"""
Extract individual symbols from legend images for reference during annotation.

This creates a visual reference guide with each symbol and its class name.

Usage:
    python extract_legend_symbols.py legend_1.png legend_2.png legend_3.png --output-dir reference/
"""

import argparse
from pathlib import Path

from PIL import Image


def create_reference_sheet(
    legend_images: list[str],
    output_dir: str,
):
    """
    Combine legend images into a reference sheet for annotation.

    Args:
        legend_images: List of paths to legend images
        output_dir: Directory to save reference materials
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Copy legend images to reference folder
    for i, img_path in enumerate(legend_images):
        img = Image.open(img_path)
        out_path = output_path / f"legend_{i+1}.png"
        img.save(out_path)
        print(f"Copied {img_path} -> {out_path}")

    # Create a class reference text file
    class_reference = output_path / "class_reference.txt"
    with open(class_reference, "w") as f:
        f.write("Blueprint Symbol Class Reference\n")
        f.write("=" * 50 + "\n\n")
        f.write("Use this as a reference when annotating symbols.\n")
        f.write("Match the symbol shape and label code to the class ID.\n\n")

        classes = [
            # Outlets
            ("0", "outlet_2way_recessed", "Filled rectangle", "2-VÄGSUTTAG INFÄLLT"),
            ("1", "outlet_2way", "U-shape", "2-VÄGSUTTAG"),
            ("2", "outlet_1way", "U-shape with 1", "1-VÄGSUTTAG"),
            ("3", "outlet_4way", "U-shape with 4", "4-VÄGSUTTAG"),
            ("4", "outlet_2way_vu", "U-shape with VU", "VU 2-VÄGSUTTAG"),
            ("5", "outlet_speaker_h", "U-shape with H", "H HÖGTALARE"),
            ("6", "outlet_sensor_bl", "U-shape with BL", "BL SENSORBLANDARE"),
            ("7", "outlet_cleaning_s", "U-shape with S", "S STÄD"),
            ("8", "outlet_fridge_k", "U-shape with K", "K KYL"),
            ("9", "outlet_timer_t", "U-shape with T", "T TIMER"),
            ("10", "outlet_bench_b", "U-shape with B", "B BÄNK"),
            ("11", "outlet_microwave_m", "U-shape with M", "M MIKRO"),
            ("12", "outlet_rangehood_f", "U-shape with F", "F SPISFLÄKT"),
            ("13", "outlet_coffee_km", "U-shape with KM", "KM KAFFEMASKIN"),
            ("14", "outlet_dishwasher_dm", "U-shape with DM", "DM DISKMASKIN"),
            ("15", "outlet_service_su", "U-shape with SU", "SU SERVICE"),
            ("16", "outlet_handlamp_hl", "U-shape with HL", "HL HANDLAMPA"),
            ("17", "outlet_hairdryer_ht", "U-shape with HT", "HT HÅRTORK"),
            ("18", "outlet_ozone_oz", "U-shape with OZ", "OZ OZON"),
            ("19", "outlet_stove_px", "U-shape with PX", "PX SPIS/PERILEX"),
            ("20", "outlet_cee_3n16a", "Special symbol", "3N/16A CEE"),
            # Switches
            ("21", "switch_door_da", "Circle with line, DA", "DA DÖRRAUTOMATIK"),
            ("22", "switch_basket_bk", "Circle with line, BK", "BK BASKETKORG"),
            ("23", "switch_shotclock_sk", "Circle with line, SK", "SK SKOTTKLOCKA"),
            ("24", "switch_dryer_tt", "Circle with line, TT", "TT TORKTUMLARE"),
            ("25", "switch_washer_tm", "Circle with line, TM", "TM TVÄTTMASKIN"),
            ("26", "switch_blinds_ja", "Circle with line, JA", "JA JALUSI"),
            ("27", "switch_curtainheater_rv", "Circle with line, RV", "RV RIDÅVÄRMARE"),
            # Special
            ("28", "floorbox_g1", "Box with G1", "G1 GOLVBOX"),
            ("29", "control_niche_mn1", "Box with MN1", "MN1 MANÖVERNISCH"),
            ("30", "emergency_solar_nbd", "Box with NBD", "NBD NÖDBRYTDON"),
            ("31", "controlbox_curtain_srv", "Box with SRV", "SRV STYRBOX"),
            ("32", "smartlock_s", "Box with S", "S SMARTLOCK"),
            ("33", "smartlock_p", "Box with P", "P SMARTLOCK"),
            ("34", "sensor_humidity_f", "Pentagon with F", "F FUKTGIVARE"),
            ("35", "sensor_temp_t", "Pentagon with T", "T TEMPGIVARE"),
            ("36", "junction_box", "Kxx label", "Kxx JUNCTION"),
        ]

        f.write("ID  | Class Name                | Symbol Shape        | Swedish Label\n")
        f.write("-" * 80 + "\n")
        for class_id, name, shape, swedish in classes:
            f.write(f"{class_id:3} | {name:25} | {shape:19} | {swedish}\n")

    print(f"\nClass reference saved to {class_reference}")
    print("\nNext steps:")
    print("1. Open the legend images in your annotation tool")
    print("2. Use class_reference.txt to map symbols to class IDs")
    print("3. Annotate the partial blueprint first")


def main():
    parser = argparse.ArgumentParser(description="Create reference materials from legend images")
    parser.add_argument("images", nargs="+", help="Legend image files")
    parser.add_argument("--output-dir", "-o", default="reference", help="Output directory")

    args = parser.parse_args()

    create_reference_sheet(args.images, args.output_dir)


if __name__ == "__main__":
    main()
