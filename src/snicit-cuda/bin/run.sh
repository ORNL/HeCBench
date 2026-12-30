#!/bin/bash
log=tab4_fig11.txt

printf "Log File - " > $log
date >> $log

echo "Running SNICIT on benchmark A..."
info=`./main -k A | grep -oP '(?<=SNICIT info:).*|PASS|FAIL'`
echo == SNICIT on A ==, $info >> $log
# ////////////////////////////////////////////////////////////////


echo "Running SNICIT on benchmark B..."
info=`./main -k B | grep -oP '(?<=SNICIT info:).*|PASS|FAIL'`
echo == SNICIT on B ==, $info >> $log
# ////////////////////////////////////////////////////////////////////


echo "Running SNICIT on benchmark C..."
info=`./main -k C | grep -oP '(?<=SNICIT info:).*|PASS|FAIL'`
echo == SNICIT on C ==, $info >> $log
# ///////////////////////////////////////////////////////////////////


if [ -f ../dataset/beyond/CIFAR-10/cifar-input.txt ] && [ -f ../dataset/beyond/CIFAR-10/cifar-label.bin ]; then
  echo "Running SNICIT on benchmark D..."
  info=`./main -k D | grep -oP '(?<=SNICIT info:).*|PASS|FAIL'`
  echo == SNICIT on D ==, $info >> $log
else
  echo "Skipping benchmark D: CIFAR-10 files not found in ../dataset/beyond/CIFAR-10"
  echo "== SNICIT on D ==, SKIPPED (missing CIFAR-10 files)" >> $log
fi

cat $log
