//  findK function

__global__
void findK(const long height,
           const knode *__restrict__ knodesD,
           const long knodes_elem,
           const record *__restrict__ recordsD,
           long *currKnodeD,
           long *offsetD,
           const int *__restrict__ keysD, 
           record *ansD)
{

  // private thread IDs
  int thid = threadIdx.x;
  int bid = blockIdx.x;

  // processtree levels
  int i;
  for(i = 0; i < height; i++){

    // if value is between the two keys
    if((knodesD[currKnodeD[bid]].keys[thid]) <= keysD[bid] && (knodesD[currKnodeD[bid]].keys[thid+1] > keysD[bid])){
      // this conditional statement is inserted to avoid crush due to but in original code
      // "offset[bid]" calculated below that addresses knodes[] in the next iteration goes outside of its bounds cause segmentation fault
      // more specifically, values saved into knodes->indices in the main function are out of bounds of knodes that they address
      if(knodesD[offsetD[bid]].indices[thid] < knodes_elem){
        offsetD[bid] = knodesD[offsetD[bid]].indices[thid];
      }
    }
    __syncthreads();

    // set for next tree level
    if(thid==0){
      currKnodeD[bid] = offsetD[bid];
    }
    __syncthreads();

  }

  //At this point, we have a candidate leaf node which may contain
  //the target record.  Check each key to hopefully find the record
  if(knodesD[currKnodeD[bid]].keys[thid] == keysD[bid]){
    ansD[bid].value = recordsD[knodesD[currKnodeD[bid]].indices[thid]].value;
  }

}
